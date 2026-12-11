"""Ollama bajo demanda: se arranca solo cuando la fábrica lo necesita.

No hace falta tener `ollama serve` abierto ni el servicio de systemd activo:

- `ensure_ollama()` mira si Ollama responde. Si no, lanza `ollama serve` en segundo
  plano y espera a que esté listo (por defecto hasta 30 s).
- Si fue la fábrica quien lo arrancó, lo apaga al terminar el programa (o cuando
  llamas a `stop_ollama()`), así no se queda ocupando memoria.
- Si ya estaba corriendo (porque lo abriste tú o tienes el servicio), lo deja en paz.

Se controla en modelos.toml:

    ollama_auto = true              # arrancarlo solo si no responde
    ollama_parar_al_salir = true    # apagarlo al terminar si lo arrancó la fábrica
"""
from __future__ import annotations

import shutil
import urllib.parse
from pathlib import Path

from . import servicio
from .servicio import Servicio, ServicioNoDisponible

OllamaUnavailable = ServicioNoDisponible
LOG_DIR = servicio.LOG_DIR

_servicios: dict[str, Servicio] = {}


def _svc(host: str) -> Servicio:
    s = _servicios.setdefault(host, Servicio("Ollama", f"{host.rstrip('/')}/api/version"))
    s.log_dir = Path(LOG_DIR)
    return s


def is_up(host: str, timeout: float = 1.5) -> bool:
    return servicio.responde(f"{host.rstrip('/')}/api/version", timeout)


def ensure_ollama(host: str = "http://localhost:11434", auto: bool = True, stop_on_exit: bool = True,
                  wait: float = 30.0, binary: str = "ollama") -> bool:
    """Garantiza que Ollama responde. Devuelve True si lo arrancó esta llamada."""
    s = _svc(host)
    if s.arriba():
        return False
    exe = shutil.which(binary)
    if auto and servicio.es_local(host) and exe is None:
        raise OllamaUnavailable("no se encuentra el programa `ollama`. En Arch: sudo pacman -S ollama-cuda")
    env = {}
    port = urllib.parse.urlparse(host).port
    if port:
        env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    return s.asegurar([exe or binary, "serve"], env=env, auto=auto, parar_al_salir=stop_on_exit, espera=wait,
                      pista_auto="Arráncalo con `ollama serve` o activa ollama_auto en modelos.toml.")


def stop_ollama() -> bool:
    """Apaga Ollama solo si lo arrancó la fábrica."""
    return any([s.parar() for s in _servicios.values()])


def started_by_us() -> bool:
    return any(s.arrancado_por_nosotros() for s in _servicios.values())


def ensure_from_config(cfg) -> bool:
    return ensure_ollama(cfg.ollama_host, auto=cfg.ollama_auto, stop_on_exit=cfg.ollama_parar_al_salir)
