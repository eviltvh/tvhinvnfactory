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
         counter: Optional[TokenCounter] = None, timeout: float = 900, meta: Optional[dict] = None) -> str:
    """Devuelve el texto de la respuesta. Si pasas `meta`, se rellena con modelo, tokens y tiempos."""
    ensure_from_config(models.cfg)
    _, m = models.llm_for(role)
    body = {
        "model": m.nombre,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "10m",
        "options": {"num_ctx": m.num_ctx, "temperature": m.temperatura, "num_predict": m.reserva_salida},
    }
    # gpt-oss en Ollama sigue mal `format` (salidas vacías o rotas): con él el esquema va solo en el
    # prompt y la respuesta se valida igual. https://docs.ollama.com/capabilities/structured-outputs
    if schema is not None and "gpt-oss" not in m.nombre:
        body["format"] = schema
    if "gpt-oss" in m.nombre:
        # Razonamiento corto: si piensa demasiado se come la reserva de salida y el JSON sale cortado.
        body["think"] = "low"
    out = _post(models.cfg.ollama_host, "/api/chat", body, timeout)
    if counter is not None and out.get("prompt_eval_count"):
        counter.calibrate(prompt, int(out["prompt_eval_count"]))
    msg = out.get("message", {})
    if meta is not None:
        meta.update({"modelo": m.nombre, "tokens_prompt": out.get("prompt_eval_count"),
                     "tokens_salida": out.get("eval_count"), "num_ctx": m.num_ctx,
                     "segundos": round((out.get("total_duration") or 0) / 1e9, 1),
                     "carga_s": round((out.get("load_duration") or 0) / 1e9, 1),
                     "cortado": out.get("done_reason") == "length"})
    if msg.get("content"):
        return msg["content"]
    # Algunos modelos con razonamiento (gpt-oss) a veces dejan el JSON en `thinking`. Pero si la
    # respuesta se cortó, ahí solo hay el razonamiento a medias (que suele citar el esquema): no vale.
    if out.get("done_reason") == "length":
        return ""
    return msg.get("thinking") or ""


def loaded_models(models: Models) -> list[str]:
    """Modelos que Ollama tiene ahora en memoria (vacío si no está corriendo)."""
    from .ollama_runtime import is_up
    if not is_up(models.cfg.ollama_host):
        return []
    with urllib.request.urlopen(f"{models.cfg.ollama_host.rstrip('/')}/api/ps", timeout=10) as r:
        return [m["name"] for m in json.load(r).get("models", [])]


def unload(models: Models, model_name: str) -> None:
    """Libera la VRAM de ese modelo. No arranca Ollama si no está corriendo."""
    from .ollama_runtime import is_up
    if is_up(models.cfg.ollama_host):
        _post(models.cfg.ollama_host, "/api/generate", {"model": model_name, "keep_alive": 0}, 60)
