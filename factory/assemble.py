"""Montaje: el Coder escribe una escena por llamada y aquí se juntan en el capítulo.

Las escenas sueltas viven en plan/chapters/cap<N>/<label>.json (una por archivo, así
reescribir una escena no toca las demás) y se montan en plan/chapters/chapter_<N>.json
en el orden de la estructura.
"""
from __future__ import annotations

import json
from pathlib import Path

from .schemas import Chapter, OutlineChapter, Scene


def scene_path(root: Path, chapter: int, label: str) -> Path:
    return root / "plan" / "chapters" / f"cap{chapter}" / f"{label}.json"


def save_scene(root: Path, chapter: int, scene: Scene) -> Path:
    path = scene_path(root, chapter, scene.label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scene.model_dump_json(by_alias=True, exclude_none=True, indent=2), encoding="utf-8")
    return path


def assemble_chapter(root: Path, outline_ch: OutlineChapter) -> tuple[Chapter, list[str]]:
    """Devuelve el capítulo montado y las escenas que faltan."""
    scenes, missing = [], []
    for sc in outline_ch.scenes:
        p = scene_path(root, outline_ch.number, sc.label)
        if p.exists():
            scenes.append(Scene.model_validate_json(p.read_text(encoding="utf-8")))
        else:
            missing.append(sc.label)
    if missing:
        return None, missing
    ch = Chapter(chapter=outline_ch.number, title=outline_ch.title, scenes=scenes)
    out = root / "plan" / "chapters" / f"chapter_{outline_ch.number}.json"
    out.write_text(ch.model_dump_json(by_alias=True, exclude_none=True, indent=2), encoding="utf-8")
    return ch, []
