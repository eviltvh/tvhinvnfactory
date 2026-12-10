"""Estado del pipeline: la fábrica siempre sabe cuál es el siguiente paso.

Todo vive en `state/pipeline.json`. Si el PC se apaga, la fábrica retoma donde
iba. Cada paso tiene un rol, dependencias, qué usa de la GPU, intentos y su
historial de errores.

Política cuando un agente falla o se atasca (para que nunca "se quede sin idea"):

1. **Reintentar** con los errores exactos en la ficha de tarea (hasta 2 reintentos).
2. **Partir** la tarea en trozos más pequeños si se puede (capítulo -> escenas).
3. **Preguntar al director** de esa área si el agente devolvió `{"bloqueado": ...}`.
4. **Escalar a ti** por Telegram/panel con la pregunta concreta. La fábrica sigue con
   otros pasos que no dependan de ese mientras esperas.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["pending", "running", "done", "failed", "waiting_human", "skipped"]
Gpu = Literal["llm", "image", "none"]
MAX_RETRIES = 2

# A quién se le pregunta cuando un agente se bloquea.
DIRECTOR_FOR = {
    "Coder": "Director de Historia",
    "Cronista": "Director de Historia",
    "Artista": "Director de Imagen",
    "Director de Historia": "Director General",
    "Director de Imagen": "Director General",
}


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    role: str
    kind: Literal["llm", "art", "gate", "tool"]
    gpu: Gpu = "none"
    description: str = ""
    depends_on: list[str] = Field(default_factory=list)
    status: Status = "pending"
    attempts: int = 0
    errors: list[str] = Field(default_factory=list)
    splittable: bool = False
    split_into: list[str] = Field(default_factory=list)
    question: Optional[str] = None        # pregunta pendiente para ti o para un director
    asked_director: bool = False
    respuesta: str = ""                   # lo que escribiste al aprobar (p. ej. "2, más misterio")
    updated_at: str = ""


class Decision(BaseModel):
    action: Literal["retry", "split", "ask_director", "escalate"]
    detail: str = ""


class Pipeline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[Step] = Field(default_factory=list)
    loaded_gpu: Gpu = "none"
    auto_gates: list[str] = Field(default_factory=list)   # puntos de aprobación en modo automático

    # ------------------------------------------------ persistencia
    @classmethod
    def load(cls, path: Path) -> "Pipeline":
        return cls.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)   # escritura atómica: un corte de luz no deja el archivo a medias

    # ------------------------------------------------ consultas
    def get(self, sid: str) -> Step:
        return next(s for s in self.steps if s.id == sid)

    def _deps_done(self, s: Step) -> bool:
        return all(self.get(d).status in ("done", "skipped") for d in s.depends_on)

    def ready(self) -> list[Step]:
        return [s for s in self.steps if s.status == "pending" and self._deps_done(s)]

    def next_step(self) -> Optional[Step]:
        """El siguiente paso listo. Prefiere los que usan lo que ya está cargado en la GPU,
        así se cambia de modelo lo menos posible."""
        ready = self.ready()
        if not ready:
            return None
        same = [s for s in ready if s.gpu in (self.loaded_gpu, "none")]
        return (same or ready)[0]

    def finished(self) -> bool:
        return all(s.status in ("done", "skipped") for s in self.steps)

    def waiting_on_human(self) -> list[Step]:
        return [s for s in self.steps if s.status == "waiting_human"]

    # ------------------------------------------------ transiciones
    def _touch(self, s: Step) -> None:
        s.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")

    def start(self, s: Step) -> None:
        if s.kind == "gate" and s.id in self.auto_gates:
            s.status = "done"
        else:
            s.status = "waiting_human" if s.kind == "gate" else "running"
        if s.gpu != "none":
            self.loaded_gpu = s.gpu
        self._touch(s)

    def complete(self, s: Step) -> None:
        s.status = "done"
        s.question = None
        self._touch(s)

    def on_failure(self, s: Step, errors: list[str]) -> Decision:
        """El resultado no validó (JSON roto, ids inexistentes, el Tester falló...)."""
        s.attempts += 1
        s.errors = (s.errors + errors)[-20:]
        self._touch(s)
        if s.attempts <= MAX_RETRIES:
            s.status = "pending"
            return Decision(action="retry", detail="; ".join(errors[:5]))
        if s.splittable and not s.split_into:
            return Decision(action="split", detail="la tarea es demasiado grande; se parte en trozos")
        return self._escalate(s, f"{s.role} falló {s.attempts} veces en '{s.id}'. Últimos errores: "
                                 + "; ".join(s.errors[-3:]))

    def on_blocked(self, s: Step, reason: str, needs: list[str]) -> Decision:
        """El agente devolvió {"bloqueado": ...}: le falta información, no inventa."""
        self._touch(s)
        q = f"{s.role} en '{s.id}' está bloqueado: {reason}. Necesita: {', '.join(needs) or '?'}"
        director = DIRECTOR_FOR.get(s.role)
        if director and not s.asked_director:
            s.asked_director = True
            s.question = q
            s.status = "pending"   # se reintenta cuando el director responda (la respuesta va al contexto)
            return Decision(action="ask_director", detail=f"{director}: {q}")
        return self._escalate(s, q)

    def _escalate(self, s: Step, question: str) -> Decision:
        s.status = "waiting_human"
        s.question = question
        return Decision(action="escalate", detail=question)

    def answer(self, sid: str, text: str) -> None:
        """Tu respuesta (desde Telegram o el panel) desbloquea el paso."""
        s = self.get(sid)
        if s.kind == "gate":
            s.respuesta = text
            self.complete(s)
        else:
            s.status, s.attempts = "pending", 0
            s.errors.append(f"RESPUESTA HUMANA: {text}")
        self._touch(s)

    def request_changes(self, gate_id: str, note: str) -> list[str]:
        """Pediste cambios en un punto de aprobación: se rehacen los pasos que produjeron lo que
        revisaste, con tu nota en su ficha de tarea, y el punto vuelve a esperar tu aprobación."""
        gate = self.get(gate_id)
        if gate.kind != "gate":
            raise ValueError(f"'{gate_id}' no es un punto de aprobación")
        if gate_id.startswith("cap") and gate_id.endswith("_gate"):
            prefix = gate_id[: -len("gate")]
            redo = [s for s in self.steps if s.id.startswith(prefix) and s.kind != "gate"
                    and not s.id.endswith("_cronista") and s.status != "skipped"]
            # Solo el Coder recibe la nota; montaje y Tester simplemente se repiten.
            targets = [s for s in redo if s.role == "Coder"]
        else:
            redo = targets = [self.get(d) for d in gate.depends_on if self.get(d).kind != "tool"] or \
                             [self.get(d) for d in gate.depends_on]
        for s in redo:
            s.status, s.attempts = "pending", 0
            self._touch(s)
        for s in targets:
            s.errors.append(f"CAMBIOS PEDIDOS POR EL AUTOR: {note}")
        gate.status = "pending"
        self._touch(gate)
        return [s.id for s in redo]

    def split(self, s: Step, children: list[Step]) -> None:
        """Sustituye un paso por varios más pequeños; lo que dependía de él depende ahora del último."""
        s.status, s.split_into = "skipped", [c.id for c in children]
        idx = self.steps.index(s)
        self.steps[idx + 1:idx + 1] = children
        for other in self.steps:
            if s.id in other.depends_on and other not in children:
                other.depends_on = [children[-1].id if d == s.id else d for d in other.depends_on]

    # ------------------------------------------------ informe para Telegram / panel
    def report(self) -> dict:
        total = len([s for s in self.steps if s.status != "skipped"])
        done = len([s for s in self.steps if s.status == "done"])
        current = [s.id for s in self.steps if s.status == "running"]
        nxt = self.next_step()
        return {
            "progreso": f"{done}/{total}",
            "porcentaje": round(100 * done / total) if total else 0,
            "en_curso": current,
            "siguiente": nxt.id if nxt else None,
            "gpu": self.loaded_gpu,
            "esperando_tu_respuesta": [{"paso": s.id, "pregunta": s.question} for s in self.waiting_on_human()],
            "fallos": [{"paso": s.id, "intentos": s.attempts} for s in self.steps if s.attempts],
        }


# ------------------------------------------------------------------ plan estándar

def initial_plan() -> Pipeline:
    """Los pasos hasta tener la estructura. Los de cada capítulo se añaden con expand_chapters."""
    S = Step
    return Pipeline(steps=[
        S(id="scout", role="Scout", kind="llm", gpu="llm", description="3 propuestas de tema"),
        S(id="gate_idea", role="Tú", kind="gate", depends_on=["scout"], description="eliges y ajustas la idea"),
        S(id="biblia", role="Director General", kind="llm", gpu="llm", depends_on=["gate_idea"]),
        S(id="estructura", role="Director de Historia", kind="llm", gpu="llm", depends_on=["biblia"]),
        S(id="gate_estructura", role="Tú", kind="gate", depends_on=["estructura"]),
        S(id="art_spec", role="Director de Imagen", kind="llm", gpu="llm", depends_on=["gate_estructura"]),
        S(id="presupuesto", role="Tester", kind="tool", depends_on=["art_spec"],
          description="comprueba que el número de imágenes cabe en el tiempo disponible"),
        S(id="hojas_referencia", role="Artista", kind="art", gpu="image", depends_on=["presupuesto"]),
        S(id="gate_aspecto", role="Tú", kind="gate", depends_on=["hojas_referencia"]),
        S(id="arte", role="Artista", kind="art", gpu="image", depends_on=["gate_aspecto"], splittable=True),
    ])


def expand_chapters(p: Pipeline, outline) -> None:
    """Añade, por capítulo: una escena por paso de Coder, montaje, Tester, aprobación y Cronista."""
    prev_chapter_end = "gate_estructura"
    for ch in outline.chapters:
        n = ch.number
        scene_ids = []
        prev = prev_chapter_end
        for sc in ch.scenes:
            sid = f"cap{n}_escena_{sc.label}"
            p.steps.append(Step(id=sid, role="Coder", kind="llm", gpu="llm", depends_on=[prev],
                                description=f"escribe la escena {sc.label}"))
            scene_ids.append(sid)
            prev = sid
        p.steps += [
            Step(id=f"cap{n}_montaje", role="Compilador", kind="tool", depends_on=scene_ids[-1:] or [prev]),
            Step(id=f"cap{n}_tester", role="Tester", kind="tool", depends_on=[f"cap{n}_montaje", "arte"]),
            Step(id=f"cap{n}_gate", role="Tú", kind="gate", depends_on=[f"cap{n}_tester"]),
            Step(id=f"cap{n}_cronista", role="Cronista", kind="llm", gpu="llm", depends_on=[f"cap{n}_gate"],
                 description="actualiza la memoria de la historia"),
        ]
        prev_chapter_end = f"cap{n}_cronista"
    p.steps.append(Step(id="arte_pendiente", role="Artista", kind="art", gpu="image", depends_on=[prev_chapter_end],
                        description="imágenes nuevas que pidieron los Coders"))
    p.steps.append(Step(id="build_final", role="Tester", kind="tool", depends_on=["arte_pendiente"],
                        description="Tester de la novela completa y build jugable"))
