"""`factory doctor`: comprueba que el PC está listo para la fábrica (Fase 0)."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .models import load_models

MIN_VRAM_MB = 15000   # una 4060 Ti de 16 GB reporta ~16380 MB


@dataclass
class Check:
    name: str
    ok: Optional[bool]     # None = aviso
    detail: str


def _gpu() -> Check:
    if not shutil.which("nvidia-smi"):
        return Check("GPU", False, "no se encuentra nvidia-smi: instala el driver de NVIDIA")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        name, total, used, driver = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as e:
        return Check("GPU", False, f"nvidia-smi falló: {e}")
    detail = f"{name}, {total} MB (usados {used} MB), driver {driver}"
    if int(total) < MIN_VRAM_MB:
        return Check("GPU", None, detail + ". Menos de 16 GB: usa el perfil 'prueba' (/perfil prueba)")
    return Check("GPU", True, detail)


def _renpy(project_root: Optional[Path]) -> Check:
    from .project import repo_env
    import os
    sdk = os.environ.get("RENPY_SDK") or repo_env().get("RENPY_SDK")
    if project_root:
        try:
            from .project import load_project
            sdk = str(load_project(project_root).renpy_sdk() or sdk or "")
        except Exception:
            pass
    if not sdk:
        return Check("Ren'Py SDK", False, "sin configurar: ejecuta scripts/instalar_arch.sh o pon RENPY_SDK")
    sh = Path(sdk).expanduser() / "renpy.sh"
    if not sh.exists():
        return Check("Ren'Py SDK", False, f"no existe {sh}")
    return Check("Ren'Py SDK", True, str(sh.parent))


def run_doctor(project_root: Optional[Path] = None) -> list[Check]:
    checks = [_gpu(), _renpy(project_root)]
    models = load_models(project_root)
    problems = models.verify()
    ollama = [p for p in problems if "Ollama" in p]
    comfy = [p for p in problems if "ComfyUI" in p]
    api = [p for p in problems if p.startswith("API ")]
    from .models import LLM_ROLES
    usados = [models.llm_for(r)[1] for r in LLM_ROLES.values() if models._safe(models.llm_for, r)]
    if any(not m.api for m in usados) or not usados:
        checks.append(Check("Ollama y modelos de texto", not ollama, "; ".join(ollama) or "todos instalados"))
    provs = sorted({m.api for m in usados if m.api})
    if provs:
        checks.append(Check(f"API de texto ({', '.join(provs)})", not api,
                            "; ".join(api) or "responde y tiene los modelos"))
    checks.append(Check("ComfyUI y checkpoints", None if comfy else True,
                        "; ".join(comfy) or "todos instalados"))
    return checks
