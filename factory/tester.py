"""El Tester: valida un capítulo o la novela entera y escribe un informe.

Pasos:
1. Chequeo de referencias (factory.checks). Si hay errores, para aquí.
2. Compila a .rpy y genera los testcases de cada rama.
3. `lint` de Ren'Py.
4. Ejecuta los testcases del capítulo con `renpy test`.
(Fase 2: revisión de continuidad con el LLM.)

El informe va a reports/test_report_<capítulo|all>.json para que el Coder lo lea.
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .checks import Issue, check_project, missing_art
from .compiler import compile_project
from .project import Project
from .testgen import gen_tests, suite_name


@dataclass
class Step:
    name: str
    ok: Optional[bool]          # None = no se pudo ejecutar
    detail: str = ""


@dataclass
class Report:
    chapter: Optional[int]
    ok: bool = False
    complete: bool = False      # False si algún paso no se pudo ejecutar (p. ej. sin SDK)
    steps: list[Step] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    finished_at: str = ""


def renpy_command(sdk: Path) -> list[str]:
    """Cómo llamar a Ren'Py desde la línea de comandos en cada sistema."""
    if platform.system() == "Windows":
        py = sdk / "lib" / "py3-windows-x86_64" / "python.exe"
        return [str(py), str(sdk / "renpy.py")]
    if platform.system() == "Darwin":
        return [str(sdk / "renpy.sh")]
    return [str(sdk / "renpy.sh")]


def _run(cmd: list[str], timeout: int) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-8000:]
    except subprocess.TimeoutExpired:
        return 124, f"se pasó del tiempo límite ({timeout}s)"
    except FileNotFoundError as e:
        return 127, str(e)


def run_tester(project: Project, chapter: Optional[int] = None, timeout: int = 600) -> Report:
    rep = Report(chapter=chapter)

    issues = check_project(project)
    rep.issues = [asdict(i) for i in issues]
    errors = [i for i in issues if i.level == "error"]
    rep.steps.append(Step("referencias", not errors, f"{len(errors)} errores, {len(issues) - len(errors)} avisos"))
    requests = missing_art(project)
    if requests:
        project.reports_dir.mkdir(parents=True, exist_ok=True)
        (project.reports_dir / "art_requests.json").write_text(
            json.dumps(requests, ensure_ascii=False, indent=2), encoding="utf-8")
        rep.steps.append(Step("arte que falta", False,
                              f"{len(requests)} imágenes pedidas por los Coders: reports/art_requests.json"))

    if not errors:
        res = compile_project(project)
        rep.steps.append(Step("compilar", True, "; ".join(res.warnings)))
        tests, problems = gen_tests(project)
        tests_path = project.game_dir / "tests" / "factory_tests.rpy"
        tests_path.parent.mkdir(parents=True, exist_ok=True)
        tests_path.write_text(tests, encoding="utf-8")
        rep.steps.append(Step("simulación de rutas", not problems, "; ".join(problems)))

        sdk = project.renpy_sdk()
        if sdk is None:
            rep.steps.append(Step("lint", None, "falta el SDK de Ren'Py (RENPY_SDK o proyecto.toml)"))
        else:
            base = renpy_command(sdk) + [str(project.root)]
            code, out = _run(base + ["lint", "--error-code"], timeout)
            rep.steps.append(Step("lint", code == 0, out))
            if code == 0:
                target = [suite_name(chapter)] if chapter else []
                code, out = _run(base + ["test", *target, "--report-detailed"], timeout)
                rep.steps.append(Step("testcases", code == 0, out))

    rep.ok = all(s.ok is not False for s in rep.steps) and any(s.ok for s in rep.steps)
    rep.complete = rep.ok and all(s.ok is not None for s in rep.steps)
    rep.finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
    project.reports_dir.mkdir(parents=True, exist_ok=True)
    name = f"test_report_{chapter if chapter else 'all'}.json"
    (project.reports_dir / name).write_text(json.dumps(asdict(rep), ensure_ascii=False, indent=2), encoding="utf-8")
    return rep
