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

import atexit
import os
import shutil
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

LOG_DIR = Path.home() / ".cache" / "tvhinvnfactory"

_started: Optional[subprocess.Popen] = None
_atexit_registered = False


class OllamaUnavailable(RuntimeError):
    pass


def is_up(host: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/version", timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def _is_local(host: str) -> bool:
    return (urllib.parse.urlparse(host).hostname or "") in ("localhost", "127.0.0.1", "::1")


def ensure_ollama(host: str = "http://localhost:11434", auto: bool = True, stop_on_exit: bool = True,
                  wait: float = 30.0, binary: str = "ollama") -> bool:
    """Garantiza que Ollama responde. Devuelve True si lo arrancó esta llamada."""
    global _started, _atexit_registered
    if is_up(host):
        return False
    if _started is not None and _started.poll() is None:
        # Lo arrancamos antes y aún está levantando.
        return _wait(host, wait, already_started=True)
    if not auto:
        raise OllamaUnavailable(f"Ollama no responde en {host} y ollama_auto = false. "
                                "Arráncalo con `ollama serve` o activa ollama_auto en modelos.toml.")
    if not _is_local(host):
        raise OllamaUnavailable(f"Ollama no responde en {host}; solo se puede arrancar solo si es local.")
    exe = shutil.which(binary)
    if exe is None:
        raise OllamaUnavailable("no se encuentra el programa `ollama`. En Arch: sudo pacman -S ollama-cuda")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(LOG_DIR / "ollama.log", "ab")
    env = dict(os.environ)
    port = urllib.parse.urlparse(host).port
    if port:
        env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    _started = subprocess.Popen([exe, "serve"], stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)   # no muere con Ctrl+C del terminal antes de tiempo
    if stop_on_exit and not _atexit_registered:
        atexit.register(stop_ollama)
        _atexit_registered = True
    return _wait(host, wait, already_started=True)


def _wait(host: str, wait: float, already_started: bool) -> bool:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if is_up(host, timeout=1.0):
            return already_started
        if _started is not None and _started.poll() is not None:
            raise OllamaUnavailable(f"`ollama serve` se cerró al arrancar (código {_started.returncode}). "
                                    f"Mira {LOG_DIR / 'ollama.log'}")
        time.sleep(0.3)
    raise OllamaUnavailable(f"Ollama no respondió en {wait:.0f} s. Mira {LOG_DIR / 'ollama.log'}")


def stop_ollama(timeout: float = 10.0) -> bool:
    """Apaga Ollama solo si lo arrancó la fábrica. Devuelve True si lo apagó."""
    global _started
    proc, _started = _started, None
    if proc is None or proc.poll() is not None:
        return False
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, AttributeError):
        proc.terminate()
    try:
        proc.wait(timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(5)
    return True


def started_by_us() -> bool:
    return _started is not None and _started.poll() is None


def ensure_from_config(cfg) -> bool:
    """Atajo con la configuración de modelos.toml (factory.models.ModelsConfig)."""
    return ensure_ollama(cfg.ollama_host, auto=cfg.ollama_auto, stop_on_exit=cfg.ollama_parar_al_salir)
