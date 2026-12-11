"""Carga una carpeta de novela.

Estructura de una novela:

    <novela>/
      proyecto.toml            # opcional: ruta del SDK de Ren'Py y de la plantilla
      plan/bible.json
      plan/art_spec.json
      plan/chapters/chapter_1.json ...
      assets/manifest.json     # imágenes generadas (opcional)
      custom/catalog.yaml      # funciones propias que el Coder puede usar
      custom/rpy/*.rpy         # tu código Ren'Py escrito a mano (la fábrica no lo toca)
      game/                    # proyecto Ren'Py generado
      reports/                 # informes del Tester
"""
from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .catalog import Entry, load_catalog
from .schemas import ArtSpec, AssetManifest, Bible, Chapter


REPO_ROOT = Path(__file__).resolve().parent.parent


def repo_env() -> dict[str, str]:
    """Variables de `.env` en la raíz del repo (las escribe scripts/instalar_arch.sh)."""
    path = REPO_ROOT / ".env"
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip().strip('"')
    return out


@dataclass
class Project:
    root: Path
    bible: Bible
    art: ArtSpec
    chapters: list[Chapter]
    manifest: AssetManifest
    catalog: dict[str, Entry]
    config: dict = field(default_factory=dict)

    @property
    def game_dir(self) -> Path:
        return self.root / "game"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def custom_rpy_dir(self) -> Path:
        return self.root / "custom" / "rpy"

    def renpy_sdk(self) -> Optional[Path]:
        sdk = os.environ.get("RENPY_SDK") or self.config.get("renpy", {}).get("sdk") or repo_env().get("RENPY_SDK")
        return Path(sdk).expanduser() if sdk else None

    def renpy_template(self) -> Optional[Path]:
        tpl = os.environ.get("RENPY_TEMPLATE") or self.config.get("renpy", {}).get("template") \
            or repo_env().get("RENPY_TEMPLATE")
        default = Path("~/ai/renpy-projects/plantilla").expanduser()
        if not tpl and (default / "game" / "screens.rpy").exists():
            tpl = str(default)
        if tpl:
            return Path(tpl).expanduser()
        # Sin plantilla configurada: la del propio SDK (la misma que usa el launcher para proyectos nuevos).
        sdk = self.renpy_sdk()
        # Solo si trae sus imágenes de interfaz (el launcher las genera al crear un proyecto).
        if sdk and (sdk / "gui" / "game" / "screens.rpy").exists() and (sdk / "gui" / "game" / "gui" / "textbox.png").exists():
            return sdk / "gui"
        return None


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _chapter_num(path: Path) -> int:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else 0


def load_project(root: Path | str) -> Project:
    root = Path(root).resolve()
    plan = root / "plan"
    chapters = [Chapter.model_validate(_json(p))
                for p in sorted((plan / "chapters").glob("chapter_*.json"), key=_chapter_num)]
    chapters.sort(key=lambda c: c.chapter)
    manifest_path = root / "assets" / "manifest.json"
    cfg_path = root / "proyecto.toml"
    return Project(
        root=root,
        bible=Bible.model_validate(_json(plan / "bible.json")),
        art=ArtSpec.model_validate(_json(plan / "art_spec.json")),
        chapters=chapters,
        manifest=AssetManifest.model_validate(_json(manifest_path)) if manifest_path.exists() else AssetManifest(),
        catalog=load_catalog(root / "custom" / "catalog.yaml"),
        config=tomllib.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {},
    )
