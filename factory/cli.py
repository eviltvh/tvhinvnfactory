"""Línea de comandos: factory check|compile|test|catalog <carpeta de la novela>."""
from __future__ import annotations

import argparse
import sys

from pydantic import ValidationError

from .catalog import catalog_for_prompt
from .checks import check_project
from .compiler import compile_project
from .project import load_project
from .testgen import gen_tests
from .tester import run_tester


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="factory", description="Fábrica local de novelas visuales")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("check", "chequea referencias sin generar nada"),
                        ("compile", "genera los .rpy en game/"),
                        ("test", "Tester completo: referencias, compilar, lint y testcases"),
                        ("catalog", "muestra el catálogo de funciones tal como lo ve el Coder")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("project", help="carpeta de la novela")
        if name == "test":
            p.add_argument("--chapter", type=int, help="probar solo este capítulo")
    args = ap.parse_args(argv)

    try:
        project = load_project(args.project)
    except (ValidationError, FileNotFoundError, ValueError) as e:
        print(f"No se pudo cargar la novela:\n{e}")
        return 2

    if args.cmd == "catalog":
        print(catalog_for_prompt(project.catalog) or "(catálogo vacío)")
        return 0

    if args.cmd == "check":
        issues = check_project(project)
        for i in issues:
            print(i)
        errors = sum(i.level == "error" for i in issues)
        print(f"{errors} errores, {len(issues) - errors} avisos")
        return 1 if errors else 0

    if args.cmd == "compile":
        issues = check_project(project)
        errors = [i for i in issues if i.level == "error"]
        for i in errors:
            print(i)
        if errors:
            print("Corrige los errores antes de compilar.")
            return 1
        res = compile_project(project)
        tests, problems = gen_tests(project)
        path = project.game_dir / "tests" / "factory_tests.rpy"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tests, encoding="utf-8")
        for w in res.warnings + problems:
            print(f"[aviso] {w}")
        print(f"{len(res.written)} archivos escritos, {len(res.skipped)} protegidos con keep-file")
        return 0

    rep = run_tester(project, args.chapter)
    for s in rep.steps:
        mark = {True: "OK ", False: "MAL", None: "-- "}[s.ok]
        first = s.detail.strip().splitlines()[0] if s.detail.strip() else ""
        print(f"[{mark}] {s.name}: {first}")
    for i in rep.issues:
        if i["level"] == "error":
            print(f"   {i['where']}: {i['msg']}")
    if not rep.ok:
        print("RESULTADO: FALLA")
    elif not rep.complete:
        print("RESULTADO: INCOMPLETO (lo de la fábrica pasa, falta probar con Ren'Py)")
    else:
        print("RESULTADO: PASA")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
