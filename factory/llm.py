"""Cliente mínimo de Ollama para los agentes.

Cada llamada:
- arranca Ollama si no está corriendo (factory.ollama_runtime),
- usa el modelo, la ventana y la temperatura que modelos.toml asigna al rol,
- pide salida JSON con el esquema dado (Ollama la fuerza con `format`),
- calibra el contador de tokens con el conteo real que devuelve Ollama.

`unload()` saca el modelo de la VRAM (keep_alive 0) antes de pasar a generar imágenes.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Optional

from .context import TokenCounter
from .models import Models
from .ollama_runtime import ensure_from_config


def _post(host: str, path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(f"{host.rstrip('/')}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(models: Models, role: str, prompt: str, schema: Optional[dict] = None,
         counter: Optional[TokenCounter] = None, timeout: float = 900) -> str:
    ensure_from_config(models.cfg)
    _, m = models.llm_for(role)
    body = {
        "model": m.nombre,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "10m",
        "options": {"num_ctx": m.num_ctx, "temperature": m.temperatura, "num_predict": m.reserva_salida},
    }
    if schema is not None:
        body["format"] = schema
    out = _post(models.cfg.ollama_host, "/api/chat", body, timeout)
    if counter is not None and out.get("prompt_eval_count"):
        counter.calibrate(prompt, int(out["prompt_eval_count"]))
    return out["message"]["content"]


def unload(models: Models, model_name: str) -> None:
    """Libera la VRAM de ese modelo. No arranca Ollama si no está corriendo."""
    from .ollama_runtime import is_up
    if is_up(models.cfg.ollama_host):
        _post(models.cfg.ollama_host, "/api/generate", {"model": model_name, "keep_alive": 0}, 60)
