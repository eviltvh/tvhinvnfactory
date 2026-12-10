"""ComfyUI bajo demanda, igual que Ollama.

- `ensure_comfyui(cfg)` arranca ComfyUI en segundo plano si no responde y espera a
  que cargue (puede tardar ~1 min la primera vez).
- Lo apaga al terminar si lo arrancó la fábrica.
- `free_vram(cfg)` le pide que suelte los modelos de la VRAM sin apagarlo, para
  pasar de la fase de imágenes a la de texto.

En modelos.toml:

    comfyui_dir = "~/ai/ComfyUI"     # dónde está instalado
    comfyui_comando = ""             # opcional: comando propio, p. ej. "~/ai/comfyui.sh"
    comfyui_auto = true
    comfyui_parar_al_salir = true
"""
from __future__ import annotations

import json
import shlex
import urllib.parse
import urllib.request
from pathlib import Path

from . import servicio
from .servicio import Servicio, ServicioNoDisponible

ComfyUIUnavailable = ServicioNoDisponible
ESPERA = 180.0

_servicios: dict[str, Servicio] = {}


def _svc(host: str) -> Servicio:
    s = _servicios.setdefault(host, Servicio("ComfyUI", f"{host.rstrip('/')}/system_stats"))
    s.log_dir = Path(servicio.LOG_DIR)
    return s


def is_up(host: str) -> bool:
    return servicio.responde(f"{host.rstrip('/')}/system_stats")


def comando(cfg) -> tuple[list[str], Path | None]:
    """El comando para arrancar ComfyUI y su carpeta de trabajo."""
    port = urllib.parse.urlparse(cfg.comfyui_host).port or 8188
    if cfg.comfyui_comando:
        parts = shlex.split(cfg.comfyui_comando)
        parts[0] = str(Path(parts[0]).expanduser())
        return parts, None
    d = Path(cfg.comfyui_dir).expanduser()
    py = d / ".venv" / "bin" / "python"
    if not (d / "main.py").exists():
        raise ComfyUIUnavailable(f"no encuentro ComfyUI en {d}: ajusta comfyui_dir en modelos.toml")
    if not py.exists():
        raise ComfyUIUnavailable(f"ComfyUI no tiene su entorno en {py}: ejecuta scripts/instalar_arch.sh")
    return [str(py), "main.py", "--listen", "127.0.0.1", "--port", str(port)], d


def ensure_comfyui(cfg, espera: float = ESPERA) -> bool:
    s = _svc(cfg.comfyui_host)
    if s.arriba():
        return False
    cmd, cwd = comando(cfg) if cfg.comfyui_auto else ([], None)
    return s.asegurar(cmd, cwd=cwd, auto=cfg.comfyui_auto, parar_al_salir=cfg.comfyui_parar_al_salir,
                      espera=espera, pista_auto="Arráncalo con ~/ai/comfyui.sh o activa comfyui_auto en modelos.toml.")


def stop_comfyui() -> bool:
    return any([s.parar() for s in _servicios.values()])


def free_vram(cfg) -> None:
    """Descarga los modelos de la VRAM (sin apagar ComfyUI). No hace nada si no está corriendo."""
    if not is_up(cfg.comfyui_host):
        return
    req = urllib.request.Request(f"{cfg.comfyui_host.rstrip('/')}/free",
                                 data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).close()
