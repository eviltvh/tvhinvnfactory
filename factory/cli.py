"""Línea de comandos: factory nueva|correr|estado|aprobar|cambios|check|compile|test|... <carpeta de la novela>."""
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
    pn = sub.add_parser("nueva", help="crea una novela nueva lista para `correr`")
    pn.add_argument("project", help="carpeta de la novela, p. ej. projects/beta")
    pn.add_argument("--idea", default="", help="tu idea en una frase (si no, el Scout propone libre)")
    pn.add_argument("--capitulos", type=int, default=2)
    pn.add_argument("--sin-showcase", action="store_true", help="no orientarla a lucir la fábrica")
    pn.add_argument("--forzar", action="store_true", help="borra lo generado y empieza de cero")
    pc = sub.add_parser("correr", help="corre la fábrica de punta a punta (retoma si se paró)")
    pc.add_argument("project", help="carpeta de la novela")
    pc.add_argument("--esperar", action="store_true",
                    help="no preguntar en la terminal: esperar las respuestas del panel, Telegram o `factory aprobar`"
                         " (se puede combinar con --semi o --auto)")
    modo = pc.add_mutually_exclusive_group()
    modo.add_argument("--auto", action="store_true", help="aprobar todo solo (prueba sin supervisión)")
    modo.add_argument("--semi", action="store_true",
                      help="semiautónomo: tú eliges la idea del Scout y el resto se aprueba solo")
    pe = sub.add_parser("estado", help="cómo va la fábrica y qué espera de ti")
    pe.add_argument("project", help="carpeta de la novela")
    for name, help_ in [("aprobar", "aprueba un punto de aprobación (o responde a una pregunta)"),
                        ("cambios", "pide cambios en un punto de aprobación")]:
        pa = sub.add_parser(name, help=help_)
        pa.add_argument("project", help="carpeta de la novela")
        pa.add_argument("paso", help="id del paso, p. ej. gate_idea")
        pa.add_argument("texto", nargs="*", help="nota (en gate_idea: número de propuesta)")
    pp = sub.add_parser("panel", help="abre el panel web: crear novelas, elegir ideas y ver el progreso")
    pp.add_argument("--puerto", type=int, default=8765)
    pp.add_argument("--carpeta", default="", help="dónde guardar las novelas (por defecto <repo>/projects)")
    pp.add_argument("--no-abrir", action="store_true", help="no abrir el navegador")
    pa2 = sub.add_parser("rehacer-arte", help="vuelve a dibujar todas las imágenes (las viejas se guardan aparte)")
    pa2.add_argument("project", help="carpeta de la novela")
    pa2.add_argument("--diseno", action="store_true", help="también rehace el diseño del Director de Imagen")
    pi = sub.add_parser("api", help="modelos por API compatible con OpenAI: listar los que hay y probarlos")
    pi.add_argument("accion", choices=["listar", "probar"])
    pi.add_argument("valores", nargs="*", help="listar [proveedor] | probar <modelo o rol> [más...]")
    pi.add_argument("--novela", default="", help="usar el modelos.toml de esta novela (si no, el del repo)")
    pi.add_argument("--buscar", default="", help="listar: solo los que contengan este texto")
    pr = sub.add_parser("resumen", help="escribe reports/resumen_beta.md con tiempos y fallos")
    pr.add_argument("project", help="carpeta de la novela")
    args = ap.parse_args(argv)

    if args.cmd == "nueva":
        from .orquestador import nueva
        try:
            avisos = nueva(Path(args.project), args.idea, args.capitulos, not args.sin_showcase, args.forzar)
        except FileExistsError as e:
            print(e)
            return 1
        for a in avisos:
            print(f"[aviso] {a}")
        print(f"Novela creada en {args.project}. Arranca con:  pynvl -m factory correr {args.project}")
        return 0
    if args.cmd == "correr":
        from .orquestador import main_correr
        base = "auto" if args.auto else "semi" if args.semi else ""
        modo = f"{base}_esperar" if base and args.esperar else base or ("esperar" if args.esperar else "terminal")
        return main_correr(Path(args.project), modo)
    if args.cmd == "rehacer-arte":
        from .orquestador import rehacer_arte
        from .panel import proceso_fabrica
        if proceso_fabrica(Path(args.project)):
            print("La fábrica está corriendo con esta novela: párala primero (botón Parar del panel o Ctrl+C).")
            return 1
        pasos = rehacer_arte(Path(args.project), args.diseno)
        print(f"Listo: se rehacen {', '.join(pasos)}. Las imágenes viejas están en assets/viejo_*.\n"
              f"Sigue con:  pynvl -m factory correr {args.project}  (o ▶ Continuar en el panel)")
        return 0
    if args.cmd == "estado":
        from .pipeline import Pipeline
        p = Pipeline.load(Path(args.project) / "state" / "pipeline.json")
        r = p.report()
        print(f"Progreso {r['progreso']} ({r['porcentaje']}%) · en curso: {', '.join(r['en_curso']) or '-'} · "
              f"siguiente: {r['siguiente'] or '-'}")
        for w in r["esperando_tu_respuesta"]:
            print(f"Te espera: {w['paso']}" + (f" — {w['pregunta']}" if w["pregunta"] else ""))
        for f in r["fallos"]:
            print(f"Reintentos: {f['paso']} ({f['intentos']})")
        return 0
    if args.cmd in ("aprobar", "cambios"):
        from .control import send_command
        from .pipeline import Pipeline
        p = Pipeline.load(Path(args.project) / "state" / "pipeline.json")
        try:
            step = p.get(args.paso)
        except StopIteration:
            print(f"No existe el paso '{args.paso}'.")
            return 1
        text = " ".join(args.texto)
        if args.cmd == "cambios" and not text:
            print("Di qué cambiar: factory cambios <novela> <paso> <nota>")
            return 2
        cmd = "cambios" if args.cmd == "cambios" else ("aprobar" if step.kind == "gate" else "responder")
        send_command(Path(args.project), cmd, args.paso, text or "aprobado", source="terminal")
        print("Hecho. La fábrica lo aplica en unos segundos.")
        return 0
    if args.cmd == "panel":
        from .panel import run_panel
        return run_panel(args.puerto, Path(args.carpeta).expanduser() if args.carpeta else None,
                         abrir=not args.no_abrir)
    if args.cmd == "resumen":
        from .orquestador import escribir_resumen
        print(escribir_resumen(Path(args.project)))
        return 0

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
    if args.cmd == "api":
        return _api_cmd(args)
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


PRUEBA_ESQUEMA = {
    "type": "object",
    "properties": {"lineas": {"type": "array", "items": {
        "type": "object", "properties": {"quien": {"type": "string"}, "texto": {"type": "string"}},
        "required": ["quien", "texto"]}}},
    "required": ["lineas"],
}
PRUEBA_PROMPT = ("Eres guionista de una novela visual. Escribe 4 líneas de diálogo en español entre Mara (zorra "
                 "kemono, sarcástica) y Teo (perro kemono, tímido) que se reencuentran en una cafetería tras años "
                 "sin verse. Responde SOLO con JSON con esta forma: "
                 '{"lineas": [{"quien": "Mara", "texto": "..."}]}')


def _api_cmd(args) -> int:
    import json
    from .agentes import extract_json
    from .llm import ApiError, api_chat, api_list_models
    from .models import LLM_ROLES, load_models
    try:
        m = load_models(Path(args.novela) if args.novela else None)
    except (ValueError, ValidationError) as e:
        print(f"modelos.toml no es válido:\n{e}")
        return 2
    if not m.cfg.api:
        print("No hay ninguna sección [api.<nombre>] en modelos.toml.")
        return 2
    if args.accion == "listar":
        provs = args.valores or list(m.cfg.api)
        rc = 0
        for prov in provs:
            if prov not in m.cfg.api:
                print(f"No hay [api.{prov}]. Hay: {', '.join(m.cfg.api)}")
                rc = 1
                continue
            try:
                ids = api_list_models(m, prov)
            except ApiError as e:
                print(f"== {prov}: error: {e}")
                rc = 1
                continue
            ids = [i for i in ids if args.buscar.lower() in i.lower()]
            print(f"== {prov} ({m.cfg.api[prov].url}): {len(ids)} modelos")
            for i in ids:
                print(f"  {i}")
        return rc
    # probar
    if not args.valores:
        print("uso: factory api probar <alias de modelos.toml o rol> [más...]")
        return 2
    rc = 0
    for v in args.valores:
        try:
            alias, llm = (v, m.cfg.llm[v]) if v in m.cfg.llm else m.llm_for(LLM_ROLES.get(v, v))
        except KeyError:
            print(f"'{v}' no es un modelo de [llm.*] ni un rol. Modelos: {', '.join(m.cfg.llm)}")
            rc = 1
            continue
        if not llm.api:
            print(f"{alias}: es de Ollama, este comando solo prueba modelos por API.")
            continue
        meta: dict = {}
        print(f"-- {alias} ({llm.nombre} en {llm.api})... ", end="", flush=True)
        try:
            text = api_chat(m, llm, PRUEBA_PROMPT, schema=PRUEBA_ESQUEMA, meta=meta)
        except ApiError as e:
            print(f"ERROR: {e}")
            rc = 1
            continue
        try:
            data = extract_json(text)
            lineas = data.get("lineas", []) if isinstance(data, dict) else []
            ok = bool(lineas) and all(isinstance(x, dict) and x.get("texto") for x in lineas)
        except Exception:
            ok, lineas = False, []
        tps = meta.get("tokens_por_s")
        print(f"{'JSON OK' if ok else 'JSON MAL'} · {meta.get('segundos')} s · "
              f"{meta.get('tokens_salida') or '?'} tokens" + (f" · {tps} tok/s" if tps else ""))
        for x in lineas[:4]:
            print(f"     {x.get('quien', '?')}: {x.get('texto', '')}")
        if not ok:
            print("     respuesta: " + json.dumps(text[:300], ensure_ascii=False))
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
