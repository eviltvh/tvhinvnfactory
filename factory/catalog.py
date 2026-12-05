"""Catálogo de funciones propias que el Coder puede usar con beats {"call": ...}.

Se describe en custom/catalog.yaml. Cada entrada es:

    minijuego_ganzua:
      kind: label            # label -> `call minijuego_ganzua(...)`; python -> `$ funcion(...)`
      description: Minijuego de abrir cerraduras. Devuelve True si el jugador gana.
      returns: bool          # opcional; con bool se puede usar "si_falla"
      params:
        dificultad: {type: int, required: true}
        tiempo: {type: float, default: 30}
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

_TYPES = {"int": int, "float": (int, float), "str": str, "bool": bool}


class Param(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["int", "float", "str", "bool"] = "str"
    required: bool = False
    default: Any = None


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["label", "python"] = "label"
    description: str = ""
    returns: Optional[Literal["bool", "none"]] = "none"
    params: dict[str, Param] = Field(default_factory=dict)

    def check_args(self, args: dict[str, Any]) -> list[str]:
        errors = []
        for name, value in args.items():
            if name not in self.params:
                errors.append(f"parámetro desconocido '{name}'")
                continue
            expected = _TYPES[self.params[name].type]
            if isinstance(value, bool) and self.params[name].type != "bool":
                errors.append(f"'{name}' debe ser {self.params[name].type}")
            elif not isinstance(value, expected):
                errors.append(f"'{name}' debe ser {self.params[name].type}")
        for name, p in self.params.items():
            if p.required and name not in args:
                errors.append(f"falta el parámetro obligatorio '{name}'")
        return errors


def load_catalog(path: Path) -> dict[str, Entry]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {name: Entry.model_validate(body or {}) for name, body in raw.items()}


def catalog_for_prompt(catalog: dict[str, Entry]) -> str:
    """Texto que se le da al Coder para que sepa qué funciones existen."""
    lines = []
    for name, e in catalog.items():
        params = ", ".join(
            f"{p}: {spec.type}{'' if spec.required else ' (opcional)'}" for p, spec in e.params.items()
        )
        ret = " -> bool (se puede usar si_falla)" if e.returns == "bool" else ""
        lines.append(f"- {name}({params}){ret}: {e.description}")
    return "\n".join(lines)
