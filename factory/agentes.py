"""Los agentes de texto: qué se le pide a cada rol, con qué formato y cómo se valida.

Cada agente:
1. arma su prompt con el gestor de contexto (ficha de tarea + secciones con prioridad),
2. llama al modelo que modelos.toml asigna a su rol, pidiendo JSON con un esquema,
3. valida la respuesta (pydantic + reglas propias). Si no vale, lanza `AgentError` con los
   errores exactos, que el pipeline mete en la ficha del siguiente intento.

Todo prompt y respuesta se guarda en state/llm/ y cada llamada deja una línea en
state/metricas.jsonl (modelo, tokens, segundos, si valió). Eso es lo que hay que mirar
para encontrar los puntos débiles.
"""
from __future__ import annotations

import functools
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .context import (Blocked, ContextBuilder, MemoryUpdate, Section, StoryMemory, TaskCard,
                      coder_scene_sections, dialogue_lines)
from .schemas import (IDENT, ArtSpec, Bible, CGSpec, Chapter, CharacterSpec, LocationSpec, Outline,
                      OutlineChapter, Scene, Theme)


class AgentError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


class AgentBlocked(Exception):
    def __init__(self, reason: str, needs: list[str]):
        super().__init__(reason)
        self.reason, self.needs = reason, needs


# ------------------------------------------------------------------ formatos de salida de los LLM

class S(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Propuestas(S):
    propuestas: list[Theme] = Field(min_length=1, max_length=3)


class PersonajeBiblia(S):
    id: str
    nombre: str
    rol: str
    descripcion: str
    pies: Literal["humanoide", "animal"] = "humanoide"
    especie: str = ""          # para pies "animal": cat, wolf, fox... (en inglés, para los tags)


def pies_ayuda(pies: str, especie: str = "") -> str:
    """Línea de ayuda de tags de pies para el Director de Imagen."""
    if pies == "animal":
        return (f"pies animales -> tags sugeridos: paw pads, animal paws, {especie or '<especie>'} paws"
                + ("" if especie else " (pon la especie en inglés: cat, wolf, fox...)"))
    return "pies humanoides -> tags sugeridos: anthro feet, five toes, human-like feet"


class VariableBiblia(S):
    nombre: str
    inicial: int = 0
    para_que: str = ""


class BibliaOut(S):
    title: str
    premise: str
    world: str
    personajes: list[PersonajeBiblia] = Field(min_length=1, max_length=4)
    variables: list[VariableBiblia] = Field(default_factory=list, max_length=4)
    finales: list[str] = Field(default_factory=list, max_length=3)


class ExpresionArte(S):
    id: str
    tags: str


class PersonajeArte(S):
    id: str
    color: str
    base_tags: str
    traje: str
    traje_tags: str
    expresiones: list[ExpresionArte] = Field(min_length=2, max_length=5)


class LugarArte(S):
    id: str
    tags: str


class CGArte(S):
    id: str
    personajes: list[str]
    tags: str


class ArteOut(S):
    personajes: list[PersonajeArte]
    lugares: list[LugarArte] = Field(min_length=1, max_length=8)
    cgs: list[CGArte] = Field(default_factory=list, max_length=3)


# Esquema plano (sin recursión) para el Coder: los modelos locales lo siguen mejor y la
# gramática de Ollama no tiene que lidiar con $ref recursivos. Luego se valida con Scene.
_VAL = {"type": ["integer", "number", "boolean", "string"]}
_CHOICE = {"type": "object", "properties": {
    "text": {"type": "string"}, "if": {"type": "string"},
    "set": {"type": "object", "additionalProperties": _VAL},
    "add": {"type": "object", "additionalProperties": {"type": "number"}},
    "jump": {"type": "string"}}, "required": ["text"]}
_BEAT_PROPS = {
    "scene": {"type": "string"}, "cg": {"type": "string"}, "show": {"type": "string"},
    "hide": {"type": "string"}, "say": {"type": "string"}, "text": {"type": "string"},
    "expr": {"type": "string"}, "outfit": {"type": "string"}, "at": {"type": "string"},
    "transition": {"type": "string"},
    "menu": {"type": "array", "items": _CHOICE},
    "set": {"type": "object", "additionalProperties": _VAL},
    "add": {"type": "object", "additionalProperties": {"type": "number"}},
    "jump": {"type": "string"}, "pause": {"type": "number"},
    "call": {"type": "string"}, "args": {"type": "object"}, "si_falla": {"type": "string"},
}
_SIMPLE_BEAT = {"type": "object", "properties": _BEAT_PROPS}
SCENE_SCHEMA = {"type": "object", "properties": {
    "label": {"type": "string"},
    "beats": {"type": "array", "items": {"type": "object", "properties": {
        **_BEAT_PROPS, "if": {"type": "string"},
        "then": {"type": "array", "items": _SIMPLE_BEAT},
        "else": {"type": "array", "items": _SIMPLE_BEAT}}}}},
    "required": ["label", "beats"]}

BEAT_RULES = """Cada beat es un objeto con EXACTAMENTE UNA clave principal:
{"scene": "<id de lugar>", "transition": "fade"}            cambia de fondo (quita a todos de pantalla)
{"cg": "<id de CG>", "transition": "dissolve"}              ilustración a pantalla completa
{"show": "<id personaje>", "expr": "<expresión>", "at": "left|center|right"}
{"hide": "<id personaje>"}
{"say": "<id personaje>", "expr": "<expresión>", "text": "..."}   (expr opcional; cambia su cara)
{"say": "narrator", "text": "..."}                            narración
{"menu": [{"text": "Opción", "add": {"<variable>": 1}, "jump": "<label>"}, {"text": "Otra"}]}
{"add": {"<variable>": 1}}   {"set": {"<variable>": 1}}
{"if": "<variable> >= 2", "then": [beats], "else": [beats]}
{"jump": "<label del plan>"}
{"pause": 1.0}
{"call": "<función del catálogo>", "args": {...}, "si_falla": "<label>"}
Reglas: textos de diálogo cortos (máx. 2 frases, < 250 caracteres); una opción de menú que no
salta continúa con el beat siguiente; si la escena no termina en jump, sigue la siguiente escena
del plan. Transiciones válidas: fade, dissolve, vpunch, hpunch, flash. No uses música."""


# ------------------------------------------------------------------ utilidades

def extract_json(text: str) -> Any:
    """Saca el primer objeto JSON de la respuesta (tolera ```json y texto alrededor)."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    if start < 0:
        raise AgentError(["la respuesta no contiene JSON"])
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(t[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError as e:
                    raise AgentError([f"JSON inválido: {e}"])
    raise AgentError(["JSON incompleto (¿se cortó la respuesta? baja la longitud o sube reserva_salida)"])


def inline_schema(schema: dict) -> dict:
    """Resuelve los $ref a $defs (no recursivos) para que la gramática de Ollama sea simple."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node and node["$ref"].startswith("#/$defs/"):
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items()
                    if k != "$defs" and not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node
    return walk(schema)


# ------------------------------------------------------------------ el modelo copia el esquema

SCHEMA_KEYS = {"type", "properties", "required", "title", "$defs", "$schema", "description",
               "additionalProperties", "items", "definitions"}


def _parece_schema(v) -> bool:
    return isinstance(v, dict) and bool(v) and set(v) <= SCHEMA_KEYS | {"minItems", "maxItems", "default",
                                                                         "enum", "anyOf", "$ref", "format"}


def desenvolver(data: Any, schema: dict) -> Any:
    """Algunos modelos (gpt-oss sin `format`) devuelven el JSON Schema en vez de los datos, lo mezclan
    con ellos o meten los datos dentro de "properties". Se rescata lo que sean datos; si no hay
    datos, el error lo dice claro para el siguiente intento."""
    if not isinstance(data, dict):
        return data
    want = set(schema.get("properties", {}))
    junk = (set(data) - want) & (SCHEMA_KEYS | {"$ref", "anyOf"})
    if not junk:
        return data
    out = {k: v for k, v in data.items() if k not in junk}
    props = data.get("properties")
    if isinstance(props, dict):
        for k, v in props.items():
            if k in want and k not in out and not _parece_schema(v) and not (
                    isinstance(v, dict) and _parece_schema(v.get("items"))):
                out[k] = v                   # datos reales metidos en "properties"
    faltan = set(schema.get("required", [])) - set(out)
    if faltan or not out:
        claves = ", ".join(sorted(want)) or "las del formato"
        raise AgentError([f"devolviste el ESQUEMA (con {', '.join(sorted(junk))}) en vez de los DATOS. Devuelve "
                          f"directamente un objeto con las claves {claves} rellenas con contenido real, como en "
                          "el ejemplo de 'Formato de salida', sin copiar el esquema"])
    return out


def rescatar_claves(text: str, schema: dict) -> Optional[dict]:
    """Último recurso cuando el modelo pega el esquema y DESPUÉS los datos, a veces con una llave de
    más que deja el JSON roto: busca cada clave del formato en el texto y se queda con el último
    valor que sea un dato (no un trozo de esquema)."""
    dec = json.JSONDecoder()
    props = inline_schema(schema).get("properties", {})

    def encaja(val, sch) -> bool:      # forma gruesa: lista de objetos / lista de textos / texto
        t = sch.get("type")
        if t == "array":
            items = sch.get("items", {})
            return isinstance(val, list) and all(encaja(v, items) for v in val)
        if t == "object" or "properties" in sch:
            return isinstance(val, dict) and not _parece_schema(val) and set(val) <= set(sch.get("properties", val))
        if t == "string":
            return isinstance(val, str)
        return True
    out = {}
    for key in schema.get("properties", {}):
        for m in re.finditer(r'"%s"\s*:\s*' % re.escape(key), text):
            try:
                val, _ = dec.raw_decode(text, m.end())
            except json.JSONDecodeError:
                continue
            if _parece_schema(val) or (isinstance(val, dict) and "items" in val) or not encaja(val, props[key]):
                continue
            out[key] = val
    faltan = set(schema.get("required", [])) - set(out)
    return out if out and not faltan else None


def plantilla(schema: dict) -> Any:
    """Esqueleto de respuesta a partir del esquema: los modelos rellenan mejor una forma que un JSON Schema."""
    def walk(n):
        if not isinstance(n, dict):
            return "..."
        if "anyOf" in n:
            return walk(next((x for x in n["anyOf"] if x.get("type") != "null"), n["anyOf"][0]))
        t = n.get("type")
        if isinstance(t, list):
            t = next((x for x in t if x != "null"), t[0])
        if t == "object" or "properties" in n:
            return {k: walk(v) for k, v in n.get("properties", {}).items()}
        if t == "array":
            return [walk(n.get("items", {}))]
        if "enum" in n:
            return " | ".join(map(str, n["enum"]))
        return {"integer": 0, "number": 0, "boolean": False}.get(t, "<texto>")
    return walk(inline_schema(schema))


def seccion_formato(schema: dict, ejemplo: Any = None) -> Section:
    forma = ejemplo if ejemplo is not None else plantilla(schema)
    texto = ("Responde SOLO con un objeto JSON con ESTA FORMA, rellenado con contenido real "
             f"({'ejemplo' if ejemplo is not None else 'plantilla'}):\n"
             + json.dumps(forma, ensure_ascii=False, indent=1)
             + "\n\nNo copies el esquema: tu respuesta no lleva 'type', 'properties', 'required' ni 'title'."
             "\nTipos exactos (JSON Schema, solo referencia):\n" + json.dumps(inline_schema(schema), ensure_ascii=False))
    return Section("Formato de salida", texto, 0)


EJEMPLO_ARTE = {
    "personajes": [{"id": "mira", "color": "#ff9e9e", "base_tags": "1girl, adult woman, mature female, tall, slender, kemonomimi, fox ears, fox tail, silver hair, long hair, blue eyes",
                    "traje": "casual", "traje_tags": "white sweater, red scarf, long skirt",
                    "expresiones": [{"id": "neutral", "tags": "closed mouth"}, {"id": "feliz", "tags": "smile"},
                                    {"id": "triste", "tags": "sad, tears"}]}],
    "lugares": [{"id": "muelle", "tags": "wooden pier, sea, sunset, no humans"}],
    "cgs": [{"id": "abrazo", "personajes": ["mira"], "tags": "standing on pier, looking at sea, night, lighthouse in background, moonlight, full body, wide shot"}]}

EJEMPLO_ESCENA = {"label": "ch1_muelle", "beats": [
    {"scene": "muelle", "transition": "fade"},
    {"show": "mira", "expr": "feliz", "at": "right"},
    {"say": "mira", "text": "¡Llegas tarde!"},
    {"say": "narrator", "text": "El viento huele a sal."},
    {"menu": [{"text": "Disculparse", "add": {"afinidad_mira": 1}}, {"text": "Encogerse de hombros"}]}]}


def pyd_errors(e: ValidationError, limit: int = 8) -> list[str]:
    out = []
    for err in e.errors()[:limit]:
        loc = ".".join(str(x) for x in err["loc"])
        out.append(f"{loc}: {err['msg']}")
    return out


def ident_errors(values: list[str], what: str) -> list[str]:
    return [f"{what} '{v}' debe usar solo minúsculas, números y _ (sin acentos ni espacios)"
            for v in values if not IDENT.match(v)]


def registrado(fn):
    """Apunta en state/metricas.jsonl si la respuesta del agente valió o por qué no."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        self._pend = None
        try:
            out = fn(self, *args, **kwargs)
            self._flush(True, [])
            return out
        except AgentError as e:
            self._flush(False, e.errors)
            raise
        except AgentBlocked as e:
            self._flush(False, [f"bloqueado: {e.reason}"])
            raise
        except Exception as e:
            self._flush(False, [f"{type(e).__name__}: {e}"])
            raise
    return wrapper


LLMCall = Callable[[str, str, Optional[dict], dict], str]   # (rol, prompt, schema, meta) -> texto


class Agentes:
    """Ejecuta los pasos de texto. `llm` se puede sustituir en los tests."""

    def __init__(self, root: Path, models, llm: Optional[LLMCall] = None):
        self.root = Path(root)
        self.models = models
        self.llm = llm or self._ollama
        self.state = self.root / "state"

    # -------------------------------------------- llamada con registro
    def _ollama(self, role: str, prompt: str, schema: Optional[dict], meta: dict) -> str:
        from .llm import chat
        return chat(self.models, role, prompt, schema=schema, meta=meta)

    def ask(self, step_id: str, role: str, card: TaskCard, sections: list[Section], schema: dict) -> Any:
        builder = ContextBuilder(self.models.window_for(role))
        built = builder.build(sections)
        meta: dict = {}
        t0 = time.time()
        text = ""
        try:
            text = self.llm(role, built.prompt, inline_schema(schema), meta)
            try:
                try:
                    data = desenvolver(extract_json(text), schema)
                except AgentError:
                    data = rescatar_claves(text, schema)
                    if data is None:
                        raise
            except AgentError as e:
                if meta.get("cortado"):
                    e.errors.insert(0, "tu respuesta se cortó por larga: piensa menos y escribe el JSON directamente, "
                                       "con textos de tags cortos")
                raise
            if isinstance(data, dict) and "bloqueado" in data and len(data) <= 2:
                b = Blocked.model_validate(data)
                raise AgentBlocked(b.bloqueado, b.necesito)
            return data
        finally:
            self._log(step_id, role, built, text, meta, time.time() - t0)

    def _log(self, step_id, role, built, text, meta, secs) -> None:
        d = self.state / "llm"
        d.mkdir(parents=True, exist_ok=True)
        n = len(list(d.glob(f"{step_id}__*.txt"))) + 1
        (d / f"{step_id}__{n}.txt").write_text(
            f"=== PROMPT ({built.tokens}/{built.budget} tokens estimados; recortadas: {built.shortened}; "
            f"quitadas: {built.dropped})\n{built.prompt}\n\n=== RESPUESTA\n{text}\n", encoding="utf-8")
        self._pend = {"paso": step_id, "rol": role, "intento": n, "segundos_total": round(secs, 1),
                      "uso_contexto": round(built.usage, 2), "secciones_quitadas": built.dropped, **meta,
                      "hora": time.strftime("%H:%M:%S")}

    def _flush(self, ok: bool, errors: list[str]) -> None:
        """La línea de métricas se escribe cuando ya se sabe si la respuesta pasó la validación."""
        line, self._pend = getattr(self, "_pend", None), None
        if line is None:
            return
        line = {**line, "ok": ok, "errores": errors[:5]}
        with open(self.state / "metricas.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    # -------------------------------------------- archivos
    def _read(self, rel: str) -> Any:
        return json.loads((self.root / rel).read_text(encoding="utf-8"))

    def _write(self, rel: str, data: Any) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, BaseModel):
            p.write_text(data.model_dump_json(by_alias=True, exclude_none=True, indent=2), encoding="utf-8")
        else:
            p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def encargo(self) -> dict:
        p = self.root / "plan" / "encargo.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"capitulos": 2, "showcase": True}

    def _gustos(self) -> str:
        p = self.state / "feedback.jsonl"
        if not p.exists():
            return ""
        notes = [json.loads(line).get("text", "") for line in p.read_text(encoding="utf-8").splitlines() if line]
        triviales = {"reintenta", "reintentar", "aprobado", "ok", "saltar", "si", "sí", ""}
        utiles = [n for n in notes if n and not n.strip().isdigit() and n.strip().lower() not in triviales
                  and "extra inputs" not in n.lower()]
        return "\n".join(f"- {n}" for n in utiles[-10:])

    def _showcase_text(self) -> str:
        if not self.encargo().get("showcase"):
            return ""
        return ("Es una BETA DE MUESTRA para lucir la fábrica: corta pero completa, con al menos una "
                "decisión que cambie algo por capítulo (afinidad o una rama), un momento con ilustración (CG), "
                "varias expresiones por personaje y un final que dependa de las decisiones.")

    @staticmethod
    def _card(role, goal, schema, acceptance, previous="", nxt="", errors=None) -> TaskCard:
        return TaskCard(role=role, goal=goal, output_schema=schema, acceptance=acceptance,
                        previous=previous, next=nxt, errors_last_try=list(errors or [])[-6:])

    # -------------------------------------------- Scout
    @registrado
    def scout(self, errors: list[str]) -> Propuestas:
        enc = self.encargo()
        schema = Propuestas.model_json_schema()
        card = self._card("Scout", "Propón 3 ideas distintas de novela visual corta.", schema, [
            "3 propuestas claramente distintas entre sí (género o tono)",
            f"cada una cabe en {enc['capitulos']} capítulos cortos (10-15 minutos de lectura cada uno)",
            "premisa concreta en 2-3 frases: protagonista, conflicto y gancho",
            "todo en español"], nxt="el autor elige una y el Director General escribe la biblia", errors=errors)
        secs = [Section("Tarea", card.render(), 0), seccion_formato(schema),
                Section("Encargo", f"Idea del autor: {enc.get('idea') or '(libre)'}\n"
                                   f"Capítulos: {enc['capitulos']}\n{self._showcase_text()}", 0),
                Section("Gustos del autor", self._gustos(), 2)]
        data = self.ask("scout", "Scout", card, secs, schema)
        try:
            out = Propuestas.model_validate(data)
        except ValidationError as e:
            raise AgentError(pyd_errors(e))
        for t in out.propuestas:
            t.target_chapters = enc["capitulos"]
            t.language = "es"
        self._write("plan/propuestas.json", out)
        return out

    def elegir_tema(self, respuesta: str) -> Theme:
        props = Propuestas.model_validate(self._read("plan/propuestas.json")).propuestas
        m = re.match(r"\s*(\d+)", respuesta or "")
        idx = int(m.group(1)) - 1 if m else 0
        theme = props[max(0, min(idx, len(props) - 1))]
        nota = re.sub(r"^\s*\d+\s*[,.:-]?\s*", "", respuesta or "").strip()
        if nota.lower() in ("aprobado", "ok", ""):
            nota = ""
        self._write("plan/theme.json", theme)
        self._write("plan/nota_idea.json", {"nota": nota})
        return theme

    # -------------------------------------------- Director General
    @registrado
    def biblia(self, errors: list[str]) -> BibliaOut:
        theme = self._read("plan/theme.json")
        nota = self._read("plan/nota_idea.json").get("nota", "") if (self.root / "plan/nota_idea.json").exists() else ""
        schema = BibliaOut.model_json_schema()
        card = self._card("Director General", "Escribe la biblia de la novela a partir de la idea elegida.", schema, [
            "2 o 3 personajes con id en minúsculas sin acentos (p. ej. 'lia', 'capitan_rojo') y nombre visible",
            "cada personaje con 'pies': 'humanoide' o 'animal' (y si es animal, 'especie' en inglés)",
            "1 a 3 variables de juego enteras (afinidad, pistas, confianza...) con valor inicial y para qué sirven",
            "2 o 3 finales posibles descritos en una frase, que dependan de esas variables",
            "mundo descrito en 3-5 frases concretas", "todo en español"],
            previous="el autor eligió esta idea", nxt="el Director de Historia hará la estructura por capítulos "
            "y el Director de Imagen diseñará a los personajes", errors=errors)
        secs = [Section("Tarea", card.render(), 0), seccion_formato(schema),
                Section("Idea elegida", json.dumps(theme, ensure_ascii=False, indent=1), 0),
                Section("Nota del autor sobre la idea", nota, 0),
                Section("Encargo", self._showcase_text(), 1), Section("Gustos del autor", self._gustos(), 2)]
        data = self.ask("biblia", "Director General", card, secs, schema)
        try:
            out = BibliaOut.model_validate(data)
        except ValidationError as e:
            raise AgentError(pyd_errors(e))
        errs = ident_errors([p.id for p in out.personajes], "El id de personaje")
        errs += ident_errors([v.nombre for v in out.variables], "La variable")
        if len({p.id for p in out.personajes}) != len(out.personajes):
            errs.append("hay ids de personaje repetidos")
        if errs:
            raise AgentError(errs)
        bible = Bible(title=out.title, premise=out.premise,
                      world=out.world + (" Finales posibles: " + " / ".join(out.finales) if out.finales else ""),
                      variables={v.nombre: v.inicial for v in out.variables})
        self._write("plan/bible.json", bible)
        self._write("plan/biblia_extra.json", out)
        return out

    # -------------------------------------------- Director de Historia
    @registrado
    def estructura(self, errors: list[str]) -> Outline:
        enc = self.encargo()
        n = enc["capitulos"]
        extra = BibliaOut.model_validate(self._read("plan/biblia_extra.json"))
        schema = Outline.model_json_schema()
        card = self._card("Director de Historia", f"Divide la historia en {n} capítulos y cada capítulo en escenas.",
                          schema, [
            f"exactamente {n} capítulos numerados desde 1",
            "3 a 5 escenas por capítulo",
            "cada label empieza por ch<número>_ y sigue en minúsculas sin acentos (p. ej. 'ch1_muelle')",
            "labels únicos en toda la novela",
            "el resumen de cada escena (2-4 frases) dice qué pasa, quién sale (por su nombre) y dónde ocurre; "
            "si hay decisión del jugador escribe [DECISIÓN] y qué variable cambia",
            "las ramas se pueden hacer con escenas alternativas: dilo en el resumen ('si elige X salta a ch1_y')",
            "el último capítulo cierra la historia con los finales de la biblia"],
            previous="el Director General escribió la biblia", nxt="el autor la aprueba y los Coders escriben "
            "cada escena por separado, solo con tu resumen", errors=errors)
        secs = [Section("Tarea", card.render(), 0), seccion_formato(schema),
                Section("Biblia", extra.model_dump_json(indent=1), 0),
                Section("Encargo", self._showcase_text(), 1), Section("Gustos del autor", self._gustos(), 2)]
        data = self.ask("estructura", "Director de Historia", card, secs, schema)
        try:
            out = Outline.model_validate(data)
        except ValidationError as e:
            raise AgentError(pyd_errors(e))
        errs = []
        if [c.number for c in out.chapters] != list(range(1, n + 1)):
            errs.append(f"los capítulos deben ser exactamente 1..{n}, son {[c.number for c in out.chapters]}")
        seen = set()
        for c in out.chapters:
            if not 2 <= len(c.scenes) <= 6:
                errs.append(f"el capítulo {c.number} tiene {len(c.scenes)} escenas (deben ser 3-5)")
            for sc in c.scenes:
                errs += ident_errors([sc.label], "El label")
                if not sc.label.startswith(f"ch{c.number}_"):
                    errs.append(f"el label '{sc.label}' debe empezar por 'ch{c.number}_'")
                if sc.label in seen:
                    errs.append(f"label repetido '{sc.label}'")
                seen.add(sc.label)
        if errs:
            raise AgentError(errs)
        self._write("plan/outline.json", out)
        return out

    # -------------------------------------------- Director de Imagen
    @registrado
    def art_spec(self, errors: list[str], max_imagenes: int) -> ArtSpec:
        extra = BibliaOut.model_validate(self._read("plan/biblia_extra.json"))
        outline = Outline.model_validate(self._read("plan/outline.json"))
        schema = ArteOut.model_json_schema()
        ids = [p.id for p in extra.personajes]
        card = self._card("Director de Imagen", "Diseña el arte: personajes, fondos y CGs, con tags Danbooru para SDXL anime (Illustrious / NoobAI).",
                          schema, [
            f"un personaje por cada id de la biblia, con esos mismos ids: {ids}",
            "base_tags en inglés estilo Danbooru que fijan el aspecto, en este orden: cuántos (1girl o 1boy), edad "
            "ADULTA (adult woman / adult man, mature female / mature male), tipo de cuerpo (tall, slender, "
            "athletic...), si es mitad animal di cuál: 'kemonomimi, cat ears, cat tail' (humano con orejas y cola) "
            "o 'anthro, furry, cat girl, grey fur' (cuerpo y cara de animal), y luego pelo, ojos y rasgos. "
            "Todos los personajes son adultos: nunca uses child, loli, young, petite, cute ni chibi",
            "traje con id corto (p. ej. 'casual') y traje_tags en inglés",
            "no pongas tags de pies, patas ni paws en base_tags: los sprites son de medio cuerpo y el juego "
            "añade los pies aparte (la línea 'pies' del contexto solo sirve para los CGs de cuerpo entero)",
            "3 a 4 expresiones por personaje; la primera es 'neutral'; ids en español sin acentos (feliz, triste, "
            "enfadada, sorprendida...) y tags en inglés (smile, crying, angry, surprised, blush...)",
            "color en hex para el nombre (#rrggbb)",
            "lugares = SITIOS físicos (p. ej. 'salon', 'jardin', 'calle'), no escenas: varias escenas comparten "
            "lugar y el id de un lugar nunca es el label de una escena; ids en minúsculas sin acentos, tags en "
            "inglés del escenario sin personas (p. ej. 'indoors, cozy spa room, wooden floor, no humans')",
            "1 o 2 CGs para los momentos clave, con los ids de los personajes que salen (máximo 2) y tags en inglés "
            "concretos en este orden: qué hace (sitting, walking, hugging...), dónde (wisteria forest, night...), "
            "luz y plano (full body / upper body, wide shot, soft lighting). Acciones simples y claras; nada "
            "abstracto como 'memory' o 'feelings', que el modelo no sabe dibujar. El aspecto lo añade la fábrica",
            f"en total (expresiones de todos + lugares + CGs) no más de {max_imagenes} imágenes"],
            previous="el autor aprobó la estructura", nxt="los Artistas generan las imágenes y los Coders solo "
            "podrán usar estos ids", errors=errors)
        plan = "\n".join(f"{s.label}: {s.summary}" for c in outline.chapters for s in c.scenes)
        secs = [Section("Tarea", card.render(), 0), seccion_formato(schema, EJEMPLO_ARTE),
                Section("Personajes de la biblia", "\n".join(
                    f"- {p.id} ({p.nombre}): {p.descripcion}\n  {pies_ayuda(p.pies, p.especie)}"
                    for p in extra.personajes), 0),
                Section("Escenas", plan, 1, short=plan[:3000]),
                Section("Mundo", extra.world, 2), Section("Gustos del autor", self._gustos(), 3)]
        data = self.ask("art_spec", "Director de Imagen", card, secs, schema)
        try:
            out = ArteOut.model_validate(data)
        except ValidationError as e:
            raise AgentError(pyd_errors(e))
        errs = []
        got = [p.id for p in out.personajes]
        if sorted(got) != sorted(ids):
            errs.append(f"los personajes deben ser exactamente {ids}, son {got}")
        for p in out.personajes:
            errs += ident_errors([p.traje] + [e.id for e in p.expresiones], f"Traje/expresión de {p.id}")
            if not re.match(r"^#[0-9a-fA-F]{6}$", p.color):
                errs.append(f"color de {p.id} '{p.color}' no es #rrggbb")
            if p.expresiones and p.expresiones[0].id != "neutral":
                errs.append(f"la primera expresión de {p.id} debe ser 'neutral'")
        errs += ident_errors([lg.id for lg in out.lugares] + [c.id for c in out.cgs], "El id de lugar/CG")
        labels = {sc.label for c in outline.chapters for sc in c.scenes}
        escenas = [lg.id for lg in out.lugares if lg.id in labels]
        if escenas:
            errs.append(f"estos lugares son labels de escenas, no sitios: {escenas}. Usa sitios físicos "
                        "(salon, jardin...) que compartan varias escenas")
        for c in out.cgs:
            bad = [x for x in c.personajes if x not in ids]
            if bad:
                errs.append(f"el CG {c.id} usa personajes que no existen: {bad}")
        total = sum(len(p.expresiones) for p in out.personajes) + len(out.lugares) + len(out.cgs)
        if total > max_imagenes:
            errs.append(f"pides {total} imágenes y el máximo es {max_imagenes}: quita expresiones o lugares")
        if errs:
            raise AgentError(errs)
        names = {p.id: p.nombre for p in extra.personajes}
        bib = {p.id: p for p in extra.personajes}
        art = ArtSpec(
            characters=[CharacterSpec(id=p.id, name=names[p.id], color=p.color, base_tags=p.base_tags,
                                      outfits=[p.traje], expressions=[e.id for e in p.expresiones],
                                      pies=bib[p.id].pies, especie=bib[p.id].especie)
                        for p in out.personajes],
            locations=[LocationSpec(id=lg.id, prompt=lg.tags) for lg in out.lugares],
            cgs=[CGSpec(id=c.id, chars=c.personajes, prompt=c.tags) for c in out.cgs])
        self._write("plan/art_spec.json", art)
        self._write("plan/art_prompts.json", out)
        return art

    # -------------------------------------------- Coder (una escena por llamada)
    @registrado
    def escena(self, step_id: str, chapter: int, label: str, errors: list[str]) -> Scene:
        from .assemble import save_scene, scene_path
        from .catalog import catalog_for_prompt
        from .project import load_project
        project = load_project(self.root)
        outline = Outline.model_validate(self._read("plan/outline.json"))
        och = next(c for c in outline.chapters if c.number == chapter)
        written = [Scene.model_validate_json(scene_path(self.root, chapter, s.label).read_text(encoding="utf-8"))
                   for s in och.scenes[: [x.label for x in och.scenes].index(label)]
                   if scene_path(self.root, chapter, s.label).exists()]
        memory = StoryMemory.load(self.state / "memory.json")
        card = self._card("Coder", f"Escribe la escena '{label}' del capítulo {chapter} como lista de beats.",
                          SCENE_SCHEMA, [
            f"label exactamente '{label}'",
            "15 a 35 beats; empieza con un beat 'scene' (un lugar de la lista) si cambia el sitio",
            "usa solo personajes, expresiones, lugares, CGs y variables que aparecen en el contexto",
            "los jump solo van a labels del plan del capítulo (o de capítulos siguientes ya planeados)",
            "diálogo natural en español, con la personalidad de cada personaje; narración breve",
            "si el resumen dice [DECISIÓN], incluye un menú de 2-3 opciones que cambie la variable indicada",
            "las escenas alternativas (ramas) terminan con jump a la escena donde se reúne la historia"],
            previous="el Director de Historia resumió esta escena", nxt="se compila a Ren'Py y el Tester prueba "
            "todas las ramas", errors=errors)
        sections = coder_scene_sections(project, memory, och, label, card, catalog_for_prompt(project.catalog),
                                        written)
        sections[1] = seccion_formato(SCENE_SCHEMA, EJEMPLO_ESCENA)
        # El reparto es pequeño: el Coder ve siempre a todos (el resumen no siempre nombra a la protagonista).
        from .context import _cast_text
        cast_full, cast_short = _cast_text(project, set(), memory)
        perfiles = ""
        if (self.root / "plan/biblia_extra.json").exists():
            extra = BibliaOut.model_validate(self._read("plan/biblia_extra.json"))
            perfiles = "\n".join(f"- {x.id} ({x.nombre}, {x.rol}): {x.descripcion}" for x in extra.personajes)
        for i, sec in enumerate(sections):
            if sec.title == "Reparto disponible":
                sections[i] = Section("Reparto disponible (ids, trajes y expresiones válidos)", cast_full, 0,
                                      short=cast_short)
            elif sec.title == "Lugares disponibles":
                sections[i] = Section("Lugares disponibles (ids para 'scene')",
                                      ", ".join(lg.id for lg in project.art.locations), 0)
        sections.append(Section("CGs disponibles (ids para 'cg')", "\n".join(
            f"- {c.id}: {c.prompt} (salen: {', '.join(c.chars)})" for c in project.art.cgs) or "(ninguno)", 1))
        sections.append(Section("Personalidad de los personajes", perfiles, 1))
        later = [s.label for c in outline.chapters if c.number > chapter for s in c.scenes[:1]]
        sections.insert(2, Section("Cómo se escriben los beats", BEAT_RULES, 0))
        sections.insert(3, Section("Variables de juego",
                                   ", ".join(f"{k} (empieza en {v})" for k, v in project.bible.variables.items())
                                   or "(ninguna)", 0))
        sections.insert(4, Section("Labels a los que puedes saltar",
                                   ", ".join([s.label for s in och.scenes] + later), 0))
        data = self.ask(step_id, "Coder", card, sections, SCENE_SCHEMA)
        if isinstance(data, dict):
            data["label"] = data.get("label") or label
        try:
            scene = Scene.model_validate(data)
        except ValidationError as e:
            raise AgentError(pyd_errors(e))
        if scene.label != label:
            raise AgentError([f"el label debe ser '{label}', no '{scene.label}'"])
        errs = self._check_scene(project, outline, chapter, scene)
        if errs:
            raise AgentError(errs)
        save_scene(self.root, chapter, scene)
        return scene

    def _check_scene(self, project, outline: Outline, chapter: int, scene: Scene) -> list[str]:
        """Pasa el chequeo de referencias de la fábrica solo sobre esta escena."""
        from .assemble import scene_path
        from .checks import check_project
        chapters = []
        for c in outline.chapters:
            scenes = []
            for s in c.scenes:
                if s.label == scene.label:
                    scenes.append(scene)
                else:
                    p = scene_path(self.root, c.number, s.label)
                    scenes.append(Scene.model_validate_json(p.read_text(encoding="utf-8")) if p.exists()
                                  else Scene(label=s.label, beats=[]))
            chapters.append(Chapter(chapter=c.number, title=c.title, scenes=scenes))
        project.chapters = chapters
        tag = f"/ {scene.label} "
        errs = [f"{i.where.split('/ ', 1)[-1]}: {i.msg}" for i in check_project(project)
                if i.level == "error" and (tag in i.where + " ")]
        for b in scene.beats:
            if b.kind == "music":
                errs.append("no uses beats 'music' (no hay pistas de audio en esta novela)")
            if b.kind == "rpy":
                errs.append("no uses beats 'rpy': usa los demás tipos")
        if not any(b.kind == "say" for b in scene.beats):
            errs.append("la escena no tiene diálogo ni narración")
        return errs

    # -------------------------------------------- Cronista
    @registrado
    def cronista(self, step_id: str, chapter: int, errors: list[str]) -> list[str]:
        from .context import apply_update
        from .project import load_project
        project = load_project(self.root)
        ch = next(c for c in project.chapters if c.chapter == chapter)
        names = {c.id: c.name for c in project.art.characters}
        lines = dialogue_lines(ch, names)
        memory = StoryMemory.load(self.state / "memory.json")
        schema = MemoryUpdate.model_json_schema()
        card = self._card("Cronista", f"Resume el capítulo {chapter} y actualiza la memoria de la historia.", schema, [
            f"chapter = {chapter}", "synopsis en una frase; summary de 100-200 palabras",
            "new_facts: hechos que ya no se pueden contradecir (ids cortos, tags con ids de personajes, "
            "importance 3 solo para lo irreversible)",
            "new_threads: misterios o promesas abiertas; resolved_threads: ids de hilos que se cerraron",
            "character_changes: solo personajes que cambiaron (status, relationships, knows)",
            "global_synopsis: la historia completa hasta ahora en menos de 150 palabras"],
            previous="el autor aprobó el capítulo", nxt="los Coders del siguiente capítulo solo verán esta memoria",
            errors=errors)
        text = "\n".join(lines)
        secs = [Section("Tarea", card.render(), 0), seccion_formato(schema),
                Section("Texto del capítulo", text, 1, short="\n".join(lines[:40] + ["[...]"] + lines[-40:])),
                Section("Memoria actual", memory.model_dump_json(exclude={"chapters"}), 2,
                        short=memory.global_synopsis),
                Section("Ids de personajes", ", ".join(names), 0)]
        data = self.ask(step_id, "Cronista", card, secs, schema)
        try:
            upd = MemoryUpdate.model_validate(data)
        except ValidationError as e:
            raise AgentError(pyd_errors(e))
        upd.chapter = chapter
        warns = apply_update(memory, upd, lines)
        memory.save(self.state / "memory.json")
        return warns


def outline_chapter(root: Path, n: int) -> OutlineChapter:
    out = Outline.model_validate_json((Path(root) / "plan" / "outline.json").read_text(encoding="utf-8"))
    return next(c for c in out.chapters if c.number == n)
