"""Gestión automática de contexto para los agentes.

Problema: un modelo local de 12-20B tiene una ventana de 8-32K tokens. Una novela
entera no cabe, y si se mete demasiado el modelo pierde el hilo; si se mete poco,
inventa o se contradice.

Solución en tres piezas:

1. **Memoria de la historia** (`StoryMemory`, en `state/memory.json`): hechos canónicos,
   hilos abiertos, estado de cada personaje y resúmenes por capítulo. Se actualiza
   después de cada capítulo aprobado con un `MemoryUpdate` que escribe un agente
   "Cronista". Los agentes nunca leen capítulos viejos completos: leen la memoria.
2. **Constructor de contexto** (`ContextBuilder`): arma el prompt de cada llamada con
   secciones priorizadas y un presupuesto de tokens calculado desde la ventana del
   modelo. Si no cabe, primero usa la versión corta de las secciones menos
   importantes, después las quita. Nunca quita la tarea ni las reglas.
3. **Ficha de tarea** (`TaskCard`): cada llamada es autónoma. Dice el objetivo, de dónde
   viene, a dónde va, qué formato devolver, cómo se juzgará y qué hacer si el agente
   no sabe cómo seguir (devolver `{"bloqueado": ...}` en vez de inventar).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field

from .schemas import Beat, Chapter, OutlineChapter, Scene

# ------------------------------------------------------------------ tokens

# Aproximación para español con tokenizadores modernos (~3.3-3.8 caracteres por token).
# Se calibra sola con los conteos reales que devuelve Ollama (prompt_eval_count).
DEFAULT_CHARS_PER_TOKEN = 3.4


class TokenCounter:
    def __init__(self, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN):
        self.cpt = chars_per_token

    def count(self, text: str) -> int:
        return int(len(text) / self.cpt) + 1

    def calibrate(self, text: str, real_tokens: int) -> None:
        """Ajusta la estimación con un conteo real (media móvil, sin saltos bruscos)."""
        if real_tokens > 50:
            observed = len(text) / real_tokens
            self.cpt = 0.8 * self.cpt + 0.2 * observed


@dataclass
class ModelWindow:
    """Ventana de un modelo y cuánto se reserva para su respuesta."""
    num_ctx: int = 16384
    reserve_output: int = 4096
    safety: float = 0.10          # margen por error de estimación

    @property
    def input_budget(self) -> int:
        return int((self.num_ctx - self.reserve_output) * (1 - self.safety))


# ------------------------------------------------------------------ memoria de la historia

class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    text: str
    chapter: int
    tags: list[str] = Field(default_factory=list)   # ids de personajes, lugares, variables
    importance: int = Field(2, ge=1, le=3)            # 3 = nunca se olvida (p. ej. una muerte)


class Thread(BaseModel):
    """Una promesa narrativa: un misterio, una pregunta abierta, algo que debe pagarse."""
    model_config = ConfigDict(extra="forbid")
    id: str
    text: str
    opened_in: int
    resolved_in: Optional[int] = None
    tags: list[str] = Field(default_factory=list)


class CharacterState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str = ""                                          # dónde está, cómo está
    relationships: dict[str, str] = Field(default_factory=dict)
    knows: list[str] = Field(default_factory=list)            # secretos que ya conoce


class ChapterSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    synopsis: str          # una frase
    summary: str           # 100-200 palabras
    last_lines: list[str] = Field(default_factory=list)  # últimas líneas para enganchar el tono


class StoryMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    global_synopsis: str = ""                      # la historia hasta ahora en <150 palabras
    facts: list[Fact] = Field(default_factory=list)
    threads: list[Thread] = Field(default_factory=list)
    characters: dict[str, CharacterState] = Field(default_factory=dict)
    chapters: dict[int, ChapterSummary] = Field(default_factory=dict)

    # -------- persistencia
    @classmethod
    def load(cls, path: Path) -> "StoryMemory":
        if path.exists():
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    # -------- consultas
    def open_threads(self) -> list[Thread]:
        return [t for t in self.threads if t.resolved_in is None]

    def relevant_facts(self, tags: Iterable[str], current_chapter: int, limit: int = 15) -> list[Fact]:
        """Hechos que importan para esta escena: comparten personajes/lugares, son importantes o recientes."""
        tags = set(tags)

        def score(f: Fact) -> float:
            s = 3.0 * len(tags & set(f.tags)) + 2.0 * f.importance
            s += max(0, 3 - (current_chapter - f.chapter))   # recencia
            return s

        ranked = sorted(self.facts, key=score, reverse=True)
        must = [f for f in ranked if f.importance == 3]
        rest = [f for f in ranked if f.importance < 3 and score(f) > 2.0 * f.importance]
        out = must + rest
        return out[:max(limit, len(must))]


class MemoryUpdate(BaseModel):
    """Lo que devuelve el Cronista tras un capítulo. Se valida y se fusiona en la memoria."""
    model_config = ConfigDict(extra="forbid")
    chapter: int
    synopsis: str
    summary: str
    new_facts: list[Fact] = Field(default_factory=list)
    new_threads: list[Thread] = Field(default_factory=list)
    resolved_threads: list[str] = Field(default_factory=list)
    character_changes: dict[str, CharacterState] = Field(default_factory=dict)
    global_synopsis: str = ""


def apply_update(mem: StoryMemory, upd: MemoryUpdate, last_lines: list[str]) -> list[str]:
    """Fusiona una actualización. Devuelve avisos (ids repetidos, hilos desconocidos)."""
    warnings = []
    known = {f.id for f in mem.facts}
    for f in upd.new_facts:
        if f.id in known:
            warnings.append(f"hecho repetido '{f.id}', se reemplaza")
            mem.facts = [x for x in mem.facts if x.id != f.id]
        mem.facts.append(f)
    thread_ids = {t.id for t in mem.threads}
    for t in upd.new_threads:
        if t.id not in thread_ids:
            mem.threads.append(t)
    for tid in upd.resolved_threads:
        t = next((x for x in mem.threads if x.id == tid), None)
        if t is None:
            warnings.append(f"hilo '{tid}' no existe")
        else:
            t.resolved_in = upd.chapter
    for cid, st in upd.character_changes.items():
        cur = mem.characters.get(cid, CharacterState())
        cur.status = st.status or cur.status
        cur.relationships.update(st.relationships)
        cur.knows = list(dict.fromkeys(cur.knows + st.knows))
        mem.characters[cid] = cur
    mem.chapters[upd.chapter] = ChapterSummary(synopsis=upd.synopsis, summary=upd.summary,
                                               last_lines=last_lines[-6:])
    if upd.global_synopsis:
        mem.global_synopsis = upd.global_synopsis
    return warnings


# ------------------------------------------------------------------ extraer de capítulos

def scene_characters(scene: Scene) -> set[str]:
    out = set()

    def walk(beats: list[Beat]):
        for b in beats:
            for k in ("show", "say"):
                v = getattr(b, k)
                if v and v not in ("", "narrator"):
                    out.add(v)
            walk(b.then or [])
            walk(b.else_ or [])
    walk(scene.beats)
    return out


def scene_tags(scene: Scene) -> set[str]:
    tags = scene_characters(scene)
    for b in scene.beats:
        if b.scene:
            tags.add(b.scene)
    return tags


def dialogue_lines(chapter: Chapter, names: dict[str, str]) -> list[str]:
    lines = []

    def walk(beats: list[Beat]):
        for b in beats:
            if b.kind == "say":
                who = names.get(b.say, "") if b.say not in ("", "narrator") else ""
                lines.append(f"{who}: {b.text}" if who else b.text)
            walk(b.then or [])
    for sc in chapter.scenes:
        walk(sc.beats)
    return lines


# ------------------------------------------------------------------ constructor de contexto

@dataclass
class Section:
    title: str
    text: str
    priority: int                 # 0 = obligatorio; más alto = se sacrifica antes
    short: Optional[str] = None   # versión comprimida si no cabe


@dataclass
class BuiltContext:
    prompt: str
    tokens: int
    budget: int
    included: list[str]
    shortened: list[str]
    dropped: list[str]

    @property
    def usage(self) -> float:
        return self.tokens / self.budget if self.budget else 0.0


class ContextOverflow(Exception):
    """Ni siquiera lo obligatorio cabe: hay que partir la tarea en trozos más pequeños."""


class ContextBuilder:
    def __init__(self, window: ModelWindow, counter: Optional[TokenCounter] = None):
        self.window = window
        self.counter = counter or TokenCounter()

    @staticmethod
    def _render(sections: list[Section], use_short: set[str]) -> str:
        parts = []
        for s in sections:
            body = s.short if s.title in use_short and s.short is not None else s.text
            if body.strip():
                parts.append(f"## {s.title}\n{body.strip()}")
        return "\n\n".join(parts)

    def build(self, sections: list[Section]) -> BuiltContext:
        """1) acorta secciones (de la menos a la más importante); 2) si aún no cabe, quita;
        3) intenta devolver lo quitado, en versión corta, si al final sobra sitio."""
        budget = self.window.input_budget
        fits = lambda secs, sh: self.counter.count(self._render(secs, sh)) <= budget  # noqa: E731
        victims = sorted([s for s in sections if s.priority > 0], key=lambda s: -s.priority)
        active = list(sections)
        shortened: set[str] = set()
        for v in victims:
            if fits(active, shortened):
                break
            if v.short is not None:
                shortened.add(v.title)
        dropped: list[Section] = []
        for v in victims:
            if fits(active, shortened):
                break
            active = [s for s in active if s is not v]
            dropped.append(v)
        for v in sorted(dropped, key=lambda s: s.priority):   # lo más importante primero
            trial = [s for s in sections if s in active or s is v]
            if fits(trial, shortened):
                active = trial
        prompt = self._render(active, shortened)
        tokens = self.counter.count(prompt)
        if tokens > budget:
            raise ContextOverflow(f"lo obligatorio ocupa {tokens} tokens y el presupuesto es {budget}")
        titles = [s.title for s in active]
        return BuiltContext(prompt, tokens, budget, titles, sorted(t for t in shortened if t in titles),
                            [s.title for s in sections if s.title not in titles])


# ------------------------------------------------------------------ ficha de tarea

class Blocked(BaseModel):
    """Lo que un agente devuelve cuando no puede seguir sin inventar."""
    model_config = ConfigDict(extra="forbid")
    bloqueado: str                  # por qué
    necesito: list[str] = Field(default_factory=list)  # qué información le falta


@dataclass
class TaskCard:
    role: str
    goal: str
    output_schema: dict
    acceptance: list[str]
    previous: str = ""        # qué pasó justo antes (paso anterior del pipeline)
    next: str = ""            # para qué se usará el resultado
    errors_last_try: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"Eres el {self.role} de una fábrica de novelas visuales.",
                 f"OBJETIVO: {self.goal}"]
        if self.previous:
            lines.append(f"VIENES DE: {self.previous}")
        if self.next:
            lines.append(f"TU RESULTADO SE USARÁ PARA: {self.next}")
        lines.append("SE ACEPTA SI:")
        lines += [f"- {a}" for a in self.acceptance]
        if self.errors_last_try:
            lines.append("TU INTENTO ANTERIOR FALLÓ POR ESTO. CORRÍGELO:")
            lines += [f"- {e}" for e in self.errors_last_try]
        lines.append("Devuelve SOLO JSON válido con el esquema indicado. Usa solo los ids que aparecen en el "
                     "contexto. Si te falta información imprescindible, no inventes: devuelve "
                     '{"bloqueado": "motivo", "necesito": ["..."]}.')
        return "\n".join(lines)


# ------------------------------------------------------------------ paquetes por rol

def _bible_text(project) -> tuple[str, str]:
    b = project.bible
    full = (f"Título: {b.title}\nPremisa: {b.premise}\nMundo: {b.world}\n"
            f"Variables: {json.dumps(b.variables, ensure_ascii=False)}\nFinales: {', '.join(b.endings)}")
    short = f"Título: {b.title}\nPremisa: {b.premise}\nVariables: {', '.join(b.variables)}"
    return full, short


def _cast_text(project, ids: set[str], memory: StoryMemory) -> tuple[str, str]:
    full, short = [], []
    for c in project.art.characters:
        if ids and c.id not in ids:
            continue
        st = memory.characters.get(c.id)
        line = f"- {c.id} ({c.name}): trajes {c.outfits}; expresiones {c.expressions}"
        full.append(line + (f"\n  estado: {st.status}; relaciones: {st.relationships}; sabe: {st.knows}" if st else ""))
        short.append(line)
    return "\n".join(full), "\n".join(short)


def _story_so_far(memory: StoryMemory, chapter: int) -> tuple[str, str]:
    prev = memory.chapters.get(chapter - 1)
    older = [f"Cap {n}: {s.synopsis}" for n, s in sorted(memory.chapters.items()) if n < chapter - 1]
    full = []
    if memory.global_synopsis:
        full.append(f"Resumen global: {memory.global_synopsis}")
    full += older
    if prev:
        full.append(f"Capítulo anterior ({chapter - 1}): {prev.summary}")
        if prev.last_lines:
            full.append("Últimas líneas:\n" + "\n".join(prev.last_lines))
    short = [memory.global_synopsis] if memory.global_synopsis else []
    if prev:
        short.append(f"Capítulo anterior: {prev.synopsis}")
    return "\n".join(full), "\n".join(short)


def coder_scene_sections(project, memory: StoryMemory, outline_ch: OutlineChapter, scene_label: str,
                         card: TaskCard, catalog_text: str, written_so_far: list[Scene]) -> list[Section]:
    """Contexto para que el Coder escriba UNA escena (no un capítulo entero: así siempre cabe)."""
    target = next(s for s in outline_ch.scenes if s.label == scene_label)
    # Personajes que probablemente salen: los nombrados en el resumen de la escena.
    mentioned = {c.id for c in project.art.characters
                 if re.search(rf"\b({re.escape(c.id)}|{re.escape(c.name)})\b", target.summary, re.I)}
    for sc in written_so_far[-1:]:
        mentioned |= scene_characters(sc)
    tags = mentioned | {loc.id for loc in project.art.locations if loc.id in target.summary}
    facts = memory.relevant_facts(tags, outline_ch.number)
    threads = memory.open_threads()
    bible_full, bible_short = _bible_text(project)
    cast_full, cast_short = _cast_text(project, mentioned, memory)
    story_full, story_short = _story_so_far(memory, outline_ch.number)
    plan = "\n".join(f"{'>> ' if s.label == scene_label else '   '}{s.label}: {s.summary}" for s in outline_ch.scenes)
    prev_scene = ""
    if written_so_far:
        names = {c.id: c.name for c in project.art.characters}
        tail = dialogue_lines(Chapter(chapter=outline_ch.number, scenes=written_so_far[-1:]), names)[-8:]
        prev_scene = f"Escena anterior ({written_so_far[-1].label}), final:\n" + "\n".join(tail)
    return [
        Section("Tarea", card.render(), 0),
        Section("Formato de salida (JSON Schema)", json.dumps(card.output_schema, ensure_ascii=False), 0),
        Section("Escena a escribir", f"label: {scene_label}\n{target.summary}", 0),
        Section("Plan del capítulo", plan, 1, short=f">> {scene_label}: {target.summary}"),
        Section("Reparto disponible", cast_full, 1, short=cast_short),
        Section("Lugares disponibles", ", ".join(l.id for l in project.art.locations), 1),
        Section("Hechos que no se pueden contradecir", "\n".join(f"- {f.text}" for f in facts), 2,
                short="\n".join(f"- {f.text}" for f in facts if f.importance == 3)),
        Section("Hilos abiertos", "\n".join(f"- {t.id}: {t.text}" for t in threads), 3,
                short="\n".join(f"- {t.text}" for t in threads[:3])),
        Section("La historia hasta ahora", story_full, 3, short=story_short),
        Section("Continuidad", prev_scene, 2),
        Section("Funciones propias disponibles", catalog_text, 4),
        Section("Biblia", bible_full, 4, short=bible_short),
    ]
