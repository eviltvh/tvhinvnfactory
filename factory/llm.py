"""Cliente mínimo de modelos de texto para los agentes: Ollama local o una API compatible con OpenAI.

Si el modelo del rol tiene `api = "<nombre>"` en modelos.toml, la llamada va a ese servidor
(/v1/chat/completions); si no, a Ollama. Para Ollama, cada llamada:
- arranca Ollama si no está corriendo (factory.ollama_runtime),
- usa el modelo, la ventana y la temperatura que modelos.toml asigna al rol,
- pide salida JSON con el esquema dado (Ollama la fuerza con `format`),
- calibra el contador de tokens con el conteo real que devuelve Ollama.

`unload()` saca el modelo de la VRAM (keep_alive 0) antes de pasar a generar imágenes.
"""
from __future__ import annotations

import json
import os
import re
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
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
    _, m = models.llm_for(role)
    if m.api:
        return api_chat(models, m, prompt, schema=schema, counter=counter, meta=meta)
    ensure_from_config(models.cfg)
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


# ============================================================ API compatible con OpenAI

class ApiError(OSError):
    """Fallo hablando con la API (red, clave, modelo inexistente...). Es OSError para que el
    orquestador lo trate como un fallo normal del paso (reintenta y, si sigue, te avisa)."""


# Por proveedor: formatos que el servidor ya rechazó en esta ejecución (no se vuelven a probar).
_FORMATO_RECHAZADO: dict[str, set[str]] = {}
_ORDEN_FORMATOS = ("json_schema", "json_object", "ninguno")


def project_root(models: Models) -> Path:
    return models.overrides_path.parent.parent


def api_key(models: Models, prov: str) -> str:
    """Clave del proveedor: secretos.toml ([api.<prov>] clave) > variable de entorno > modelos.toml."""
    from .models import REPO_DEFAULT
    for p in (project_root(models) / "secretos.toml", Path("secretos.toml"), REPO_DEFAULT.parent / "secretos.toml"):
        if p.exists():
            sec = tomllib.loads(p.read_text(encoding="utf-8")).get("api", {}).get(prov, {})
            if sec.get("clave"):
                return str(sec["clave"])
    cfg = models.cfg.api[prov]
    if cfg.clave_env and os.environ.get(cfg.clave_env):
        return os.environ[cfg.clave_env]
    return cfg.clave


def _headers(models: Models, prov: str) -> dict:
    h = {"Content-Type": "application/json", **models.cfg.api[prov].cabeceras}
    key = api_key(models, prov)
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def _api_request(models: Models, prov: str, method: str, path: str, body: Optional[dict] = None,
                 timeout: Optional[float] = None) -> dict:
    cfg = models.cfg.api[prov]
    url = f"{cfg.url.rstrip('/')}{path}"
    data = json.dumps(body).encode() if body is not None else None
    last: Exception | None = None
    for intento in range(max(1, cfg.reintentos)):
        req = urllib.request.Request(url, data=data, method=method, headers=_headers(models, prov))
        try:
            with urllib.request.urlopen(req, timeout=timeout or cfg.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:600]
            if e.code in (429, 500, 502, 503, 504) and intento + 1 < cfg.reintentos:
                espera = float(e.headers.get("Retry-After") or 0) or 2 ** (intento + 1)
                time.sleep(min(espera, 60))
                last = ApiError(f"HTTP {e.code}: {detail}")
                continue
            hint = {401: " (clave incorrecta o sin poner)", 403: " (sin permiso para ese modelo)",
                    404: " (¿url o nombre de modelo mal?)", 402: " (sin saldo)"}.get(e.code, "")
            err = ApiError(f"HTTP {e.code}{hint}: {detail}")
            err.code, err.detail = e.code, detail
            raise err
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = ApiError(f"no se pudo conectar con {url} ({getattr(e, 'reason', e)})")
            if intento + 1 < cfg.reintentos:
                time.sleep(2 ** (intento + 1))
                continue
        except json.JSONDecodeError as e:
            raise ApiError(f"{url} no devolvió JSON ({e})")
    raise last or ApiError(f"falló {url}")


def _rechaza_formato(err: ApiError) -> bool:
    """¿El 400/422 es porque el servidor no entiende response_format?"""
    if getattr(err, "code", 0) not in (400, 422, 500):
        return False
    d = getattr(err, "detail", "").lower()
    return any(w in d for w in ("response_format", "json_schema", "json_object", "structured", "grammar",
                                "not supported", "unsupported"))


def _response_format(formato: str, schema: dict) -> Optional[dict]:
    if formato == "json_schema":
        return {"type": "json_schema", "json_schema": {"name": "respuesta", "schema": schema, "strict": False}}
    if formato == "json_object":
        return {"type": "json_object"}
    return None


def _quitar_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def api_chat(models: Models, m, prompt: str, schema: Optional[dict] = None,
             counter: Optional[TokenCounter] = None, meta: Optional[dict] = None) -> str:
    prov = m.api
    cfg = models.cfg.api[prov]
    body = {"model": m.nombre, "messages": [{"role": "user", "content": prompt}],
            "temperature": m.temperatura, "max_tokens": m.reserva_salida, "stream": False}
    formatos = list(_ORDEN_FORMATOS[_ORDEN_FORMATOS.index(cfg.formato):]) if schema is not None else ["ninguno"]
    formatos = [f for f in formatos if f not in _FORMATO_RECHAZADO.get(prov, set())] or ["ninguno"]
    t0 = time.time()
    out = None
    for i, formato in enumerate(formatos):
        rf = _response_format(formato, schema) if schema is not None else None
        b = {**body, **({"response_format": rf} if rf else {})}
        try:
            out = _api_request(models, prov, "POST", "/chat/completions", b)
            break
        except ApiError as e:
            if rf and _rechaza_formato(e) and i + 1 < len(formatos):
                _FORMATO_RECHAZADO.setdefault(prov, set()).add(formato)
                continue
            raise
    if "error" in out and not out.get("choices"):
        raise ApiError(f"la API respondió con error: {json.dumps(out['error'], ensure_ascii=False)[:600]}")
    try:
        choice = out["choices"][0]
    except (KeyError, IndexError, TypeError):
        raise ApiError(f"respuesta sin 'choices': {json.dumps(out, ensure_ascii=False)[:400]}")
    msg = choice.get("message") or {}
    usage = out.get("usage") or {}
    if counter is not None and usage.get("prompt_tokens"):
        counter.calibrate(prompt, int(usage["prompt_tokens"]))
    cortado = choice.get("finish_reason") == "length"
    if meta is not None:
        meta.update({"modelo": m.nombre, "api": prov, "tokens_prompt": usage.get("prompt_tokens"),
                     "tokens_salida": usage.get("completion_tokens"), "num_ctx": m.num_ctx,
                     "segundos": round(time.time() - t0, 1), "carga_s": 0.0, "cortado": cortado})
        if usage.get("completion_tokens") and meta["segundos"]:
            meta["tokens_por_s"] = round(usage["completion_tokens"] / meta["segundos"], 1)
    content = msg.get("content")
    if isinstance(content, list):     # algunos servidores devuelven partes
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    content = _quitar_think(content or "")
    if content:
        return content
    if cortado:
        return ""
    # Modelos con razonamiento: a veces el JSON queda en el campo de razonamiento.
    return msg.get("reasoning_content") or msg.get("reasoning") or ""


def api_list_models(models: Models, prov: str) -> list[str]:
    """Ids de modelos que ofrece el proveedor (GET /models). Vacío si no lo publica."""
    try:
        out = _api_request(models, prov, "GET", "/models", timeout=30)
    except ApiError as e:
        if getattr(e, "code", 0) in (404, 405):
            return []
        raise
    data = out.get("data", out.get("models", [])) if isinstance(out, dict) else out
    ids = []
    for d in data or []:
        if isinstance(d, dict):
            ids.append(d.get("id") or d.get("name") or "")
        elif isinstance(d, str):
            ids.append(d)
    return sorted(i for i in ids if i)
