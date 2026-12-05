"""Buzón de órdenes entre el bot de Telegram (o el panel) y la fábrica.

El bot nunca escribe `state/pipeline.json` directamente: si lo hiciera a la vez que la
fábrica, uno pisaría los cambios del otro. En vez de eso deja órdenes en
`state/inbox.jsonl` y la fábrica las aplica al principio de cada paso con
`apply_inbox`. La pausa es un archivo aparte (`state/control.json`) que la fábrica
consulta antes de empezar cada paso.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

from .pipeline import Pipeline

Command = Literal["aprobar", "cambios", "responder", "pausa", "reanudar"]


def state_dir(root: Path) -> Path:
    return Path(root) / "state"


def send_command(root: Path, cmd: Command, step: str = "", text: str = "", source: str = "telegram") -> None:
    d = state_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    entry = {"cmd": cmd, "step": step, "text": text, "source": source, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(d / "inbox.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if cmd in ("pausa", "reanudar"):
        set_paused(root, cmd == "pausa")


def set_paused(root: Path, paused: bool) -> None:
    d = state_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "control.json").write_text(json.dumps({"paused": paused}), encoding="utf-8")


def is_paused(root: Path) -> bool:
    p = state_dir(root) / "control.json"
    return bool(json.loads(p.read_text(encoding="utf-8")).get("paused")) if p.exists() else False


def take_commands(root: Path) -> list[dict]:
    """Saca las órdenes pendientes. Renombra el archivo antes de leerlo para no perder
    las que el bot escriba mientras tanto."""
    inbox = state_dir(root) / "inbox.jsonl"
    if not inbox.exists():
        return []
    taken = inbox.with_suffix(f".{os.getpid()}.{time.time_ns()}.taking")
    inbox.replace(taken)
    lines = taken.read_text(encoding="utf-8").splitlines()
    taken.unlink()
    return [json.loads(line) for line in lines if line.strip()]


def apply_inbox(root: Path, pipeline: Pipeline) -> list[str]:
    """Aplica las órdenes al pipeline. Devuelve un registro legible de lo hecho."""
    log = []
    feedback = state_dir(root) / "feedback.jsonl"
    for c in take_commands(root):
        try:
            if c["cmd"] == "aprobar":
                pipeline.answer(c["step"], c.get("text") or "aprobado")
                log.append(f"aprobado {c['step']}")
            elif c["cmd"] == "cambios":
                redo = pipeline.request_changes(c["step"], c["text"])
                log.append(f"cambios en {c['step']}: se rehacen {', '.join(redo)}")
            elif c["cmd"] == "responder":
                pipeline.answer(c["step"], c["text"])
                log.append(f"respuesta a {c['step']}")
            else:
                log.append(c["cmd"])
            if c.get("text"):
                # Tus notas se guardan para que los directores aprendan tus gustos.
                with open(feedback, "a", encoding="utf-8") as f:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
        except (StopIteration, ValueError) as e:
            log.append(f"orden ignorada {c}: {e or 'paso inexistente'}")
    return log
