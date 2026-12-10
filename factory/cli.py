"""Línea de comandos: factory check|compile|test|catalog <carpeta de la novela>."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    pm = sub.add_parser("modelos", help="ver o cambiar qué modelo usa cada rol")
    pm.add_argument("project", help="carpeta de la novela")
    pm.add_argument("accion", nargs="?", default="ver", choices=["ver", "usar", "perfil", "reset", "verificar"])
    pm.add_argument("valores", nargs="*", help="usar <rol> <modelo> | perfil <nombre>")
    pd = sub.add_parser("doctor", help="comprueba GPU, Ollama, ComfyUI y Ren'Py (Fase 0)")
    pd.add_argument("project", nargs="?", help="carpeta de la novela (opcional)")
    pt = sub.add_parser("telegram", help="arranca el bot de Telegram para esta novela")
    pt.add_argument("project", help="carpeta de la novela")
    args = ap.parse_args(argv)

    if args.cmd == "doctor":
        from .doctor import run_doctor
        print("Comprobando... (si Ollama o ComfyUI no están abiertos los arranco un momento; puede tardar un minuto)")
        checks = run_doctor(Path(args.project) if args.project else None)
        for c in checks:
            print(f"[{ {True: 'OK ', False: 'MAL', None: 'ojo'}[c.ok] }] {c.name}: {c.detail}")
        bad = [c for c in checks if c.ok is False]
        print("Listo para la fábrica." if not bad else f"{len(bad)} cosas por arreglar.")
        return 1 if bad else 0
    if args.cmd == "modelos":
        return _models_cmd(args)
    if args.cmd == "telegram":
        from .telegram_bot import run_bot
        return run_bot(Path(args.project))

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


def _models_cmd(args) -> int:
    from .models import load_models
    try:
        m = load_models(Path(args.project))
        if args.accion == "usar":
            if len(args.valores) != 2:
                print("uso: factory modelos <novela> usar <rol> <modelo>")
                return 2
            print("Hecho:", m.use(*args.valores))
        elif args.accion == "perfil":
            print(m.use_profile(args.valores[0] if args.valores else ""))
        elif args.accion == "reset":
            m.reset()
            print("Cambios rápidos borrados; se usa modelos.toml.")
        elif args.accion == "verificar":
            problems = m.verify()
            for pr in problems:
                print(f"[aviso] {pr}")
            print("Todo instalado." if not problems else f"{len(problems)} problemas")
            return 1 if problems else 0
        print(load_models(Path(args.project)).table())
        return 0
    except (ValueError, KeyError) as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
