"""Esquemas de los archivos que se pasan los roles de la fábrica.

Cada rol lee y escribe JSON que valida contra estos modelos. Si un LLM devuelve
algo que no valida, el orquestador reintenta la llamada con el error.
"""
from __future__ import annotations

import re
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


def _ident(value: str, what: str) -> str:
    if not IDENT.match(value):
        raise ValueError(f"{what} '{value}' debe usar solo minúsculas, números y _ (y no empezar por número)")
    return value


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- Scout / directores

class Theme(Strict):
    """Lo que propone el Scout (punto de aprobación 1)."""
    title: str
    genre: str
    tone: str
    premise: str
    audience: str = "general"
    language: str = "es"
    target_chapters: int = Field(5, ge=1, le=30)


class Bible(Strict):
    """Biblia de la novela, del Director General."""
    title: str
    language: str = "es"
    premise: str
    world: str = ""
    # Variables de juego (afinidad, flags) con su valor inicial.
    variables: dict[str, Union[bool, int, float, str]] = Field(default_factory=dict)
    endings: list[str] = Field(default_factory=list)

    @field_validator("variables")
    @classmethod
    def _vars(cls, v: dict[str, Any]) -> dict[str, Any]:
        for name in v:
            _ident(name, "La variable")
        return v


class OutlineScene(Strict):
    label: str
    summary: str


class OutlineChapter(Strict):
    number: int
    title: str
    summary: str
    scenes: list[OutlineScene] = Field(default_factory=list)


class Outline(Strict):
    """Estructura del Director de Historia (punto de aprobación 2)."""
    chapters: list[OutlineChapter]


# ---------------------------------------------------------------- Director de Imagen

class CharacterSpec(Strict):
    id: str
    name: str
    color: str = "#ffffff"
    base_tags: str = ""
    outfits: list[str] = Field(default_factory=lambda: ["default"])
    expressions: list[str] = Field(default_factory=lambda: ["neutral"])
    # Estilo de pies: decide qué variante de pies se ve en el juego (ver gen_pies en compiler.py)
    # y qué tags sugiere el contexto del Director de Imagen.
    pies: Literal["humanoide", "animal"] = "humanoide"
    especie: str = ""      # opcional, solo para pies "animal": cat, wolf, fox...

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        return _ident(v, "El id de personaje")

    @field_validator("outfits", "expressions")
    @classmethod
    def _names(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("debe tener al menos un elemento")
        for name in v:
            _ident(name, "El traje/expresión")
        return v

    @property
    def default_outfit(self) -> str:
        return self.outfits[0]

    @property
    def default_expr(self) -> str:
        return self.expressions[0]


class LocationSpec(Strict):
    id: str
    prompt: str = ""

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        return _ident(v, "El id de lugar")


class CGSpec(Strict):
    id: str
    chars: list[str] = Field(default_factory=list)
    prompt: str = ""

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        return _ident(v, "El id de CG")


class ArtSpec(Strict):
    characters: list[CharacterSpec] = Field(default_factory=list)
    locations: list[LocationSpec] = Field(default_factory=list)
    cgs: list[CGSpec] = Field(default_factory=list)

    def character(self, cid: str) -> Optional[CharacterSpec]:
        return next((c for c in self.characters if c.id == cid), None)


class Asset(Strict):
    """Una imagen generada por los Artistas."""
    image: str  # nombre de imagen Ren'Py, p. ej. "mira school happy" o "bg rooftop"
    file: str   # ruta relativa a game/, p. ej. "images/chars/mira/school_happy.png"
    status: Literal["pending", "done", "rejected"] = "done"
    seed: Optional[int] = None
    prompt: str = ""


class AssetManifest(Strict):
    assets: list[Asset] = Field(default_factory=list)


# ---------------------------------------------------------------- Coders: capítulos

BEAT_KINDS = ("scene", "cg", "show", "hide", "say", "menu", "set", "add", "if",
              "jump", "call", "music", "pause", "rpy", "end")


class Choice(Strict):
    text: str
    condition: Optional[str] = Field(None, alias="if")
    set: dict[str, Union[bool, int, float, str]] = Field(default_factory=dict)
    add: dict[str, Union[int, float]] = Field(default_factory=dict)
    jump: Optional[str] = None

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Beat(Strict):
    """Un paso de una escena. Debe tener exactamente una de las claves de BEAT_KINDS."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    scene: Optional[str] = None           # id de lugar
    cg: Optional[str] = None              # id de CG
    show: Optional[str] = None            # id de personaje
    hide: Optional[str] = None
    say: Optional[str] = None             # id de personaje; "" o "narrator" = narrador
    menu: Optional[list[Choice]] = None
    set: Optional[dict[str, Union[bool, int, float, str]]] = None
    add: Optional[dict[str, Union[int, float]]] = None
    if_: Optional[str] = Field(None, alias="if")
    jump: Optional[str] = None
    call: Optional[str] = None            # nombre en custom/catalog.yaml
    music: Optional[str] = None           # nombre de pista, o "stop"
    pause: Optional[float] = None
    rpy: Optional[str] = None             # Ren'Py crudo
    end: Optional[bool] = None

    # Modificadores
    text: Optional[str] = None
    outfit: Optional[str] = None
    expr: Optional[str] = None
    at: Optional[str] = None
    transition: Optional[str] = None
    then: Optional[list["Beat"]] = None
    else_: Optional[list["Beat"]] = Field(None, alias="else")
    args: dict[str, Any] = Field(default_factory=dict)
    si_falla: Optional[str] = None        # label al que saltar si la función devuelve False

    @property
    def kind(self) -> str:
        for k in BEAT_KINDS:
            attr = "if_" if k == "if" else k
            if getattr(self, attr) is not None:
                return k
        raise AssertionError("beat sin tipo")

    @model_validator(mode="after")
    def _one_kind(self) -> "Beat":
        kinds = [k for k in BEAT_KINDS if getattr(self, "if_" if k == "if" else k) is not None]
        if len(kinds) != 1:
            raise ValueError(f"cada beat necesita exactamente una de {BEAT_KINDS}, tiene {kinds or 'ninguna'}")
        k = kinds[0]
        if k == "say" and self.text is None:
            raise ValueError("un beat 'say' necesita 'text'")
        if k == "if" and not self.then:
            raise ValueError("un beat 'if' necesita 'then'")
        if k != "if" and (self.then is not None or self.else_ is not None):
            raise ValueError("'then'/'else' solo van con 'if'")
        if k != "call" and (self.args or self.si_falla):
            raise ValueError("'args'/'si_falla' solo van con 'call'")
        if k == "menu" and not self.menu:
            raise ValueError("un menú necesita al menos una opción")
        return self


Beat.model_rebuild()


class Scene(Strict):
    label: str
    beats: list[Beat]

    @field_validator("label")
    @classmethod
    def _label(cls, v: str) -> str:
        return _ident(v, "El label")


class Chapter(Strict):
    chapter: int = Field(ge=1)
    title: str = ""
    scenes: list[Scene] = Field(min_length=1)
