"""El orquestador: corre la fábrica de punta a punta sobre una carpeta de novela.

    pynvl -m factory nueva   projects/beta --idea "..." --capitulos 2
    pynvl -m factory correr  projects/beta

Paso a paso según state/pipeline.json (factory/pipeline.py): Scout -> tu elección ->
biblia -> estructura -> tu aprobación -> arte (spec, hojas de referencia, tu aprobación,
el resto) -> por capítulo: una escena por llamada del Coder, montaje, Tester, tu
aprobación y Cronista -> Tester final.

Los puntos de aprobación se contestan en la terminal, o desde Telegram / otra terminal
con `--esperar` (el bot y `factory aprobar` dejan la orden en state/inbox.jsonl).
Si lo paras (Ctrl+C, apagón), `correr` retoma donde iba.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Optional

from .agentes import AgentBlocked, AgentError, Agentes, ArteOut, Propuestas, outline_chapter
from .artistas import (BG_NEG, BG_TAGS, CG_NEG, EDAD_NEG, NEGATIVE, QUALITY, SPRITE_NEG, SPRITE_TAGS,
                       ComfyBackend, ImageJob, adulto, cut_out, new_seed, sin_pies, tags)
from .compiler import bg_image, cg_image, char_image, compile_project, expected_images
from .context import ContextOverflow
from .control import apply_inbox, is_paused, send_command
from .pipeline import Pipeline, Step, expand_chapters, initial_plan
from .project import REPO_ROOT, load_project, repo_env
from .schemas import ArtSpec, Asset, AssetManifest, Outline

SHOWCASE_MAX_IMAGENES = 32


# ------------------------------------------------------------------ crear una novela

def nueva(root: Path, idea: str = "", capitulos: int = 2, showcase: bool = True, force: bool = False) -> list[str]:
    """Crea la carpeta de una novela nueva lista para `correr`. Devuelve avisos."""
    root = Path(root)
    avisos = []
    if (root / "state" / "pipeline.json").exists() and not force:
        raise FileExistsError(f"{root} ya tiene una novela en marcha. Usa `correr` para seguir o --forzar "
                              "para empezar de cero (borra plan/, state/, assets/ y game/).")
    if force:
        for d in ("plan", "state", "assets", "game", "reports"):
            shutil.rmtree(root / d, ignore_errors=True)
    (root / "plan" / "chapters").mkdir(parents=True, exist_ok=True)
    (root / "custom" / "rpy").mkdir(parents=True, exist_ok=True)
    sdk = repo_env().get("RENPY_SDK", "")
    tpl = ""
    plantilla = Path(repo_env().get("RENPY_TEMPLATE", "~/ai/renpy-projects/plantilla")).expanduser()
    sdk_gui = Path(sdk).expanduser() / "gui" if sdk else None
    if (plantilla / "game" / "screens.rpy").exists():
        tpl = str(plantilla)
    elif sdk_gui and (sdk_gui / "game" / "gui" / "textbox.png").exists():
        tpl = str(sdk_gui)
    elif sdk:
        avisos.append("No hay plantilla de interfaz: crea un proyecto vacío con el launcher de Ren'Py en "
                      f"{plantilla} (o pon su ruta en [renpy] template de proyecto.toml) para tener menú y Opciones.")
    else:
        avisos.append("No hay RENPY_SDK en .env: el Tester no podrá pasar lint ni testcases.")
    max_img = SHOWCASE_MAX_IMAGENES if showcase else 120
    (root / "proyecto.toml").write_text(
        "# Creado por `factory nueva`.\n[renpy]\n"
        + (f'sdk = "{sdk}"\n' if sdk else '# sdk = "~/ai/renpy-8.5.3-sdk"\n')
        + (f'template = "{tpl}"\n' if tpl else '# template = "~/ruta/a/proyecto_vacio"\n')
        + f"\n[limites]\nmax_imagenes = {max_img}\n", encoding="utf-8")
    demo_custom = REPO_ROOT / "examples" / "demo" / "custom"
    if showcase and demo_custom.is_dir():
        # Para lucir el Ren'Py propio: el minijuego de ejemplo queda disponible para el Coder.
        shutil.copytree(demo_custom, root / "custom", dirs_exist_ok=True)
    elif not (root / "custom" / "catalog.yaml").exists():
        (root / "custom" / "catalog.yaml").write_text("# Funciones propias para el Coder.\n", encoding="utf-8")
    (root / "plan" / "encargo.json").write_text(json.dumps(
        {"idea": idea, "capitulos": capitulos, "showcase": showcase}, ensure_ascii=False, indent=2), encoding="utf-8")
    initial_plan().save(root / "state" / "pipeline.json")
    return avisos


# ------------------------------------------------------------------ el orquestador

class Fabrica:
    def __init__(self, root: Path, models=None, agentes: Optional[Agentes] = None, backend=None,
                 modo: str = "terminal", out: Callable[[str], None] = print,
                 inp: Callable[[str], str] = input, espera: float = 3.0):
        from .models import load_models
        self.root = Path(root).resolve()
        self.models = models or load_models(self.root)
        self.agentes = agentes or Agentes(self.root, self.models)
        self.backend = backend
        # terminal | esperar | auto | semi, y auto_esperar / semi_esperar (el panel web: lo que
        # no se aprueba solo se espera en el buzón en vez de preguntar en la terminal o pararse).
        self.modo = modo
        self.out, self.inp, self.espera = out, inp, espera
        self.pp = self.root / "state" / "pipeline.json"
        self.gpu = "none"
        self._avisado: set[str] = set()

    # -------------------------------------------- registro
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.out(line)
        self.root.joinpath("state").mkdir(exist_ok=True)
        with open(self.root / "state" / "fabrica.log", "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d ") + line + "\n")

    def _load(self) -> Pipeline:
        return Pipeline.load(self.pp)

    # -------------------------------------------- bucle
    def correr(self, max_pasos: Optional[int] = None) -> int:
        if not self.pp.exists():
            self.out(f"{self.root} no tiene state/pipeline.json. Créala con: pynvl -m factory nueva {self.root}")
            return 2
        p = self._load()
        for s in p.steps:            # un corte a mitad de paso lo deja en 'running'
            if s.status == "running":
                s.status = "pending"
        p.save(self.pp)
        pasos = 0
        try:
            while True:
                p = self._load()
                for entry in apply_inbox(self.root, p):
                    self.log(f"orden recibida: {entry}")
                p.save(self.pp)
                if is_paused(self.root):
                    self._esperar_msg("pausa", "En pausa (/reanudar en Telegram).")
                    time.sleep(self.espera)
                    continue
                if p.finished():
                    self.log("¡Novela terminada! " + self._como_jugar())
                    return 0
                step = p.next_step()
                if step is None:
                    waiting = p.waiting_on_human()
                    if not waiting:
                        self.log("No hay pasos listos ni nada esperando: revisa state/pipeline.json.")
                        return 1
                    if self._humano(p, waiting[0]) == "salir":
                        self.log("Parado. Retoma cuando quieras con `correr`.")
                        return 0
                    continue
                self._paso(p, step)
                pasos += 1
                if max_pasos and pasos >= max_pasos:
                    return 0
        except KeyboardInterrupt:
            p = self._load()
            for s in p.steps:
                if s.status == "running":
                    s.status = "pending"
            p.save(self.pp)
            self.log("Interrumpido. Retoma con `correr` (no se pierde nada de lo ya hecho).")
            return 130

    # -------------------------------------------- un paso
    def _paso(self, p: Pipeline, step: Step) -> None:
        p.start(step)
        p.save(self.pp)
        if step.kind == "gate":
            # auto: aprueba todo solo. semi: solo te pregunta la idea (gate_idea); el resto se aprueba solo.
            base = self.modo.removesuffix("_esperar")
            if base == "auto" or (base == "semi" and step.id != "gate_idea"):
                p.answer(step.id, "1" if step.id == "gate_idea" else "aprobado (modo auto)")
                p.save(self.pp)
                self.log(f"{step.id}: aprobado automáticamente")
            return
        if step.errors and step.errors[-1].strip().lower() == "respuesta humana: saltar":
            step.errors.append("saltado por el autor")
            p.complete(step)
            p.save(self.pp)
            self.log(f"↷ {step.id} saltado por ti")
            return
        self._cambiar_gpu("none" if self._por_api(step) else step.gpu)
        t0 = time.time()
        self.log(f"→ {step.id} ({step.role}){' intento ' + str(step.attempts + 1) if step.attempts else ''}")
        errs = [e for e in step.errors][-6:]
        try:
            res = self._hacer(p, step, errs)
            if res == "rehacer":      # el Tester devolvió escenas a los Coders
                p.save(self.pp)
                return
            p.complete(step)
            self.log(f"✓ {step.id} en {time.time() - t0:.0f}s{(': ' + res) if isinstance(res, str) and res else ''}")
        except AgentBlocked as e:
            d = p.on_blocked(step, e.reason, e.needs)
            if d.action == "ask_director":
                step.errors.append("EL DIRECTOR RESPONDE: decide lo más coherente con la biblia y el plan, "
                                   "sin inventar personajes, lugares ni variables nuevos.")
            self.log(f"! {step.id} bloqueado: {e.reason} -> {d.action}")
        except (AgentError, ContextOverflow, ValueError, KeyError, RuntimeError, OSError) as e:
            errors = e.errors if isinstance(e, AgentError) else [f"{type(e).__name__}: {e}"]
            d = p.on_failure(step, errors)
            if d.action == "split":
                d = p._escalate(step, f"{step.id} sigue fallando: " + "; ".join(errors[:3]))
            self.log(f"✗ {step.id} falló ({time.time() - t0:.0f}s): {'; '.join(errors[:3])[:400]} -> {d.action}")
        p.save(self.pp)

    def _por_api(self, step: Step) -> bool:
        """Un paso de texto cuyo modelo va por API no usa la GPU: ComfyUI puede seguir cargado."""
        if step.gpu != "llm" or not step.role:
            return False
        try:
            return bool(self.models.llm_for(step.role)[1].api)
        except KeyError:
            return False

    def _cambiar_gpu(self, gpu: str) -> None:
        """Texto e imagen no caben juntos en 16 GB: se descarga uno antes de usar el otro."""
        if gpu == "none" or gpu == self.gpu:
            return
        try:
            if gpu == "image":
                from .llm import loaded_models, unload
                for name in loaded_models(self.models):
                    unload(self.models, name)
                    self.log(f"  VRAM: descargado {name} de Ollama")
            elif gpu == "llm" and self.gpu == "image":
                from .comfyui_runtime import free_vram
                free_vram(self.models.cfg)
                self.log("  VRAM: ComfyUI soltó sus modelos")
        except OSError as e:
            self.log(f"  aviso: no se pudo liberar VRAM ({e})")
        self.gpu = gpu

    def _hacer(self, p: Pipeline, step: Step, errs: list[str]):
        a = self.agentes
        sid = step.id
        if sid == "scout":
            props = a.scout(errs)
            return f"{len(props.propuestas)} propuestas"
        if sid == "biblia":
            theme = a.elegir_tema(p.get("gate_idea").respuesta)
            out = a.biblia(errs)
            return f"'{theme.title}', {len(out.personajes)} personajes"
        if sid == "estructura":
            outline = a.estructura(errs)
            p.steps = [s for s in p.steps if not (s.id.startswith("cap") or s.id in ("arte_pendiente", "build_final"))]
            expand_chapters(p, outline)
            first = next(s for s in p.steps if s.id.startswith("cap1_escena_"))
            first.depends_on.append("art_spec")
            return f"{len(outline.chapters)} capítulos, {sum(len(c.scenes) for c in outline.chapters)} escenas"
        if sid == "art_spec":
            art = a.art_spec(errs, self._max_imagenes())
            return f"{len(expected_images(art))} imágenes"
        if sid == "presupuesto":
            art = ArtSpec.model_validate_json((self.root / "plan" / "art_spec.json").read_text(encoding="utf-8"))
            n = len(expected_images(art))
            return f"{n} imágenes (~{n * 25 // 60 + 1} min en una 4060 Ti)"
        if sid in ("hojas_referencia", "arte", "arte_pendiente"):
            return Artistas(self).run(sid, errs)
        m = re.match(r"cap(\d+)_(escena_(.+)|montaje|tester|cronista)$", sid)
        if m:
            n = int(m.group(1))
            if m.group(3):
                sc = a.escena(sid, n, m.group(3), errs)
                return f"{len(sc.beats)} beats"
            if m.group(2) == "montaje":
                from .assemble import assemble_chapter
                ch, missing = assemble_chapter(self.root, outline_chapter(self.root, n))
                if missing:
                    raise RuntimeError(f"faltan escenas: {missing}")
                compile_project(load_project(self.root))
                return f"{len(ch.scenes)} escenas montadas y compiladas"
            if m.group(2) == "tester":
                return self._tester(p, step, n)
            if m.group(2) == "cronista":
                warns = a.cronista(sid, n, errs)
                return "; ".join(warns)
        if sid == "build_final":
            return self._final()
        raise RuntimeError(f"no sé ejecutar el paso '{sid}'")

    def _max_imagenes(self) -> int:
        import tomllib
        cfg = self.root / "proyecto.toml"
        conf = tomllib.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}
        return int(conf.get("limites", {}).get("max_imagenes", SHOWCASE_MAX_IMAGENES))

    # -------------------------------------------- Tester
    def _tester(self, p: Pipeline, step: Step, n: int):
        from .tester import run_tester
        rep = run_tester(load_project(self.root), n)
        for s in rep.steps:
            mark = {True: "OK ", False: "MAL", None: "-- "}[s.ok]
            first = s.detail.strip().splitlines()[0] if s.detail.strip() else ""
            self.log(f"   [{mark}] {s.name}: {first[:160]}")
        if rep.ok:
            return "pasa" if rep.complete else "pasa sin Ren'Py (falta el SDK)"
        # Errores de referencias: vuelven al Coder de cada escena.
        by_scene: dict[str, list[str]] = {}
        for i in rep.issues:
            if i["level"] == "error" and "/ " in i["where"]:
                label = i["where"].split("/ ", 1)[1].split(" ")[0]
                by_scene.setdefault(label, []).append(f"{i['where']}: {i['msg']}")
        step.attempts += 1
        if by_scene and step.attempts <= 3:
            for label, errors in by_scene.items():
                sid = f"cap{n}_escena_{label}"
                if any(s.id == sid for s in p.steps):
                    s = p.get(sid)
                    s.status, s.attempts = "pending", 0
                    s.errors += [f"EL TESTER ENCONTRÓ: {e}" for e in errors[:5]]
            for sid in (f"cap{n}_montaje", f"cap{n}_tester"):
                p.get(sid).status = "pending"
            self.log(f"   el Tester devuelve {len(by_scene)} escena(s) al Coder: {', '.join(by_scene)}")
            return "rehacer"
        detail = next((s.detail for s in rep.steps if s.ok is False), "")
        raise RuntimeError(f"el Tester falla en el capítulo {n}: {detail.strip()[-1500:]} "
                           f"(informe: reports/test_report_{n}.json)")

    def _final(self) -> str:
        from .tester import run_tester
        rep = run_tester(load_project(self.root), None)
        resumen = escribir_resumen(self.root)
        if not rep.ok:
            detail = next((s.detail for s in rep.steps if s.ok is False), "")
            raise RuntimeError(f"el Tester final falla: {detail.strip()[-1500:]}")
        return f"Tester final {'pasa' if rep.complete else 'pasa (sin Ren’Py)'}; informe en {resumen}"

    def _como_jugar(self) -> str:
        sdk = load_project(self.root).renpy_sdk()
        cmd = f"{sdk}/renpy.sh {self.root}" if sdk else f"<SDK de Ren'Py>/renpy.sh {self.root}"
        return f"Juega con:  {cmd}   ·  Informe: {self.root / 'reports' / 'resumen_beta.md'}"

    # -------------------------------------------- cuando la fábrica te necesita
    def _esperar_msg(self, key: str, msg: str) -> None:
        if key not in self._avisado:
            self._avisado.add(key)
            self.log(msg)

    def _humano(self, p: Pipeline, step: Step) -> Optional[str]:
        key = f"{step.id}|{step.updated_at}"
        if key not in self._avisado:
            self._avisado.add(key)
            self.out("\n" + "=" * 70)
            try:
                self.out(self._presentar(step))
            except (OSError, ValueError, KeyError) as e:
                self.out(f"Te espera '{step.id}' ({step.description or step.role}). (No pude mostrar el detalle: {e})")
            self.out("=" * 70)
        if self.modo in ("auto", "semi") and step.kind != "gate":   # sin _esperar: nadie contesta
            # En modo automático no hay nadie a quien esperar: se para y lo dice.
            self.log(f"Parado: '{step.id}' necesita tu ayuda (ver arriba). Contesta con "
                     f"`pynvl -m factory aprobar {self.root} {step.id} <respuesta>` o 'saltar', y vuelve a `correr`.")
            return "salir"
        if self.modo not in ("terminal", "semi"):
            self._esperar_msg(f"esp|{key}", f"Esperando tu respuesta en '{step.id}': Telegram (/aprobar {step.id}, "
                              f"/cambios {step.id} <nota>) o en otra terminal: "
                              f"pynvl -m factory aprobar {self.root} {step.id} [nota]")
            time.sleep(self.espera)
            return None
        if step.kind == "gate":
            ayuda = ("Enter = aprobar · escribe una nota = aprobar con esa nota · 'c <nota>' = pedir cambios · "
                     "'q' = salir")
            if step.id == "gate_idea":
                ayuda = "Número de la propuesta (1-3), opcional una nota ('2, más oscuro') · 'c <nota>' = otras ideas · 'q' = salir"
        else:
            ayuda = ("Escribe tu respuesta o indicación (Enter = reintentar tal cual) · 'saltar' = dar el paso por "
                     "bueno y seguir · 'q' = salir")
        try:
            txt = self.inp(f"{ayuda}\n> ").strip()
        except EOFError:
            return "salir"
        if txt.lower() in ("q", "salir"):
            return "salir"
        if re.match(r"^(c|cambios)\s+", txt, re.I) and step.kind == "gate":
            send_command(self.root, "cambios", step.id, re.sub(r"^(c|cambios)\s+", "", txt, flags=re.I),
                         source="terminal")
        elif step.kind == "gate":
            send_command(self.root, "aprobar", step.id, txt or "aprobado", source="terminal")
        else:
            send_command(self.root, "responder", step.id, txt or "reintenta", source="terminal")
        return None

    def _presentar(self, step: Step) -> str:
        r = self.root
        if step.id == "gate_idea":
            props = Propuestas.model_validate_json((r / "plan/propuestas.json").read_text(encoding="utf-8"))
            lines = ["PUNTO DE APROBACIÓN 1: elige la idea"]
            for i, t in enumerate(props.propuestas, 1):
                lines.append(f"\n[{i}] {t.title}  ({t.genre}; {t.tone})\n    {t.premise}")
            return "\n".join(lines)
        if step.id == "gate_estructura":
            out = Outline.model_validate_json((r / "plan/outline.json").read_text(encoding="utf-8"))
            bible = json.loads((r / "plan/biblia_extra.json").read_text(encoding="utf-8"))
            lines = [f"PUNTO DE APROBACIÓN 2: biblia y estructura de «{bible['title']}»",
                     f"Premisa: {bible['premise']}",
                     "Personajes: " + "; ".join(f"{x['nombre']} ({x['rol']})" for x in bible["personajes"]),
                     "Variables: " + ", ".join(v["nombre"] for v in bible["variables"])]
            for c in out.chapters:
                lines.append(f"\nCapítulo {c.number}: {c.title}")
                lines += [f"  - {s.label}: {s.summary}" for s in c.scenes]
            lines.append(f"\n(archivos: {r / 'plan/outline.json'} y {r / 'plan/biblia_extra.json'})")
            return "\n".join(lines)
        if step.id == "gate_aspecto":
            man = _manifest(r)
            files = [r / "game" / a.file for a in man.assets if a.image.split()[0] != "bg" and a.status == "done"]
            return ("PUNTO DE APROBACIÓN 3: aspecto de los personajes\nMíralos (p. ej. con xdg-open):\n"
                    + "\n".join(f"  {f}" for f in files)
                    + "\nPara rehacer uno: c <id>: tags: <tags en inglés que añadir>   (p. ej. 'c mira: tags: short hair')"
                    "\n'c otra' rehace todos con otra semilla.")
        m = re.match(r"cap(\d+)_gate$", step.id)
        if m:
            n = m.group(1)
            rep = r / "reports" / f"test_report_{n}.json"
            ok = json.loads(rep.read_text(encoding="utf-8")).get("ok") if rep.exists() else None
            return (f"PUNTO DE APROBACIÓN: capítulo {n}\nTester: {'pasa' if ok else 'revisa el informe'} ({rep})\n"
                    f"Texto: {r / 'plan' / 'chapters' / f'chapter_{n}.json'}\n"
                    f"Ya lo puedes jugar: {self._como_jugar().split('·')[0].replace('Juega con:', '').strip()}\n"
                    "'c <nota>' hace que los Coders reescriban el capítulo con tu nota.")
        return f"LA FÁBRICA NECESITA TU AYUDA en '{step.id}':\n{step.question}"


# ------------------------------------------------------------------ Artistas

def _manifest(root: Path) -> AssetManifest:
    p = root / "assets" / "manifest.json"
    return AssetManifest.model_validate_json(p.read_text(encoding="utf-8")) if p.exists() else AssetManifest()


def _game_size(root: Path) -> tuple[int, int]:
    gui = root / "game" / "gui.rpy"
    if gui.exists():
        m = re.search(r"gui\.init\((\d+),\s*(\d+)\)", gui.read_text(encoding="utf-8"))
        if m:
            return int(m.group(1)), int(m.group(2))
    return 1920, 1080


def _fit(path: Path, kind: str, size: tuple[int, int]) -> None:
    """Ajusta la imagen al tamaño del juego: fondos/CGs llenan la pantalla, sprites caben de alto."""
    try:
        from PIL import Image
    except ImportError:
        return
    w, h = size
    img = Image.open(path)
    if kind == "char":
        th = int(h * 0.92)
        img = img.resize((int(img.width * th / img.height), th), Image.LANCZOS)
    else:
        scale = max(w / img.width, h / img.height)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        left, top = (img.width - w) // 2, (img.height - h) // 2
        img = img.crop((left, top, left + w, top + h))
    img.save(path)


def _cuenta(base: str, n: int) -> str:
    """Tags de cuántos personajes salen (solo, 2girls, 1boy 1girl...)."""
    if n == 0:
        return "no humans, scenery"
    low = base.lower()
    g = len(re.findall(r"\b1girl\b", low))
    b = len(re.findall(r"\b1boy\b", low))
    if g + b != n:
        return "solo" if n == 1 else f"{n} characters"
    parts = ([f"{g}girl" if g == 1 else f"{g}girls"] if g else []) + ([f"{b}boy" if b == 1 else f"{b}boys"] if b else [])
    return ", ".join(parts + (["solo"] if n == 1 else []))


class Artistas:
    def __init__(self, fab: Fabrica):
        self.fab = fab
        self.root = fab.root
        self.models = fab.models
        self.backend = fab.backend or ComfyBackend(fab.models)
        self.art = ArtSpec.model_validate_json((self.root / "plan/art_spec.json").read_text(encoding="utf-8"))
        prompts = self.root / "plan/art_prompts.json"
        self.prompts = ArteOut.model_validate_json(prompts.read_text(encoding="utf-8")) if prompts.exists() else None
        self.man = _manifest(self.root)
        self.size = _game_size(self.root)

    def _save(self) -> None:
        p = self.root / "assets" / "manifest.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.man.model_dump_json(indent=2), encoding="utf-8")

    def _done(self, image: str) -> Optional[Asset]:
        a = next((x for x in self.man.assets if x.image == image), None)
        return a if a and a.status == "done" and (self.root / "game" / a.file).exists() else None

    def _tags(self, cid: str) -> tuple[str, str, dict[str, str]]:
        c = self.art.character(cid)
        if self.prompts:
            p = next(x for x in self.prompts.personajes if x.id == cid)
            return p.base_tags, p.traje_tags, {e.id: e.tags for e in p.expresiones}
        return c.base_tags, "", {e: e for e in c.expressions}

    def _job(self, kind: str, prompt: str, negative: str, seed: int, init: Optional[Path] = None,
             denoise: float = 1.0) -> ImageJob:
        """prompt y negative sin tags de calidad: los pone el perfil del modelo."""
        _, m = self.models.image_for(kind)
        prompt = ", ".join(tags(m.calidad or QUALITY, prompt))
        negative = NEGATIVE + negative + (", " + m.negativo if m.negativo else "")
        return ImageJob(prompt=prompt, negative=negative, width=m.ancho, height=m.alto, steps=m.pasos, cfg=m.cfg,
                        seed=seed, checkpoint=m.checkpoint, init_image=init, denoise=denoise, workflow=m.workflow,
                        sampler=m.sampler, scheduler=m.scheduler, hires=m.hires, hires_denoise=m.hires_denoise,
                        hires_steps=m.hires_pasos)

    def _look(self, cid: str) -> str:
        """Aspecto fijo del personaje para sprites: adulto y sin tags de pies."""
        return adulto(sin_pies(self._tags(cid)[0]))

    def _gen(self, image: str, rel: str, kind: str, job: ImageJob) -> Path:
        dest = self.root / "game" / rel
        raw = self.root / "assets" / "raw" / Path(rel).name
        t0 = time.time()
        info = self.backend.generate(job, raw)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw, dest)
        metodo = ""
        if kind == "char":
            metodo = cut_out(dest)
        _fit(dest, kind, self.size)
        self.man.assets = [a for a in self.man.assets if a.image != image]
        self.man.assets.append(Asset(image=image, file=rel, seed=job.seed, prompt=job.prompt))
        self._save()
        secs = time.time() - t0
        with open(self.root / "state" / "metricas_arte.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"imagen": image, "segundos": round(secs, 1), "seed": job.seed, "recorte": metodo,
                                "img2img": job.init_image is not None, **(info or {})}, ensure_ascii=False) + "\n")
        self.fab.log(f"   imagen {image} ({secs:.0f}s{', recorte ' + metodo if metodo else ''})")
        return raw

    def _neutral_rel(self, cid: str) -> tuple[str, str]:
        c = self.art.character(cid)
        o, e = c.default_outfit, c.default_expr
        return char_image(cid, o, e), f"images/chars/{cid}/{cid}_{o}_{e}.png"

    def run(self, sid: str, errs: list[str]) -> str:
        cambios = next((e for e in reversed(errs) if e.startswith("CAMBIOS PEDIDOS POR EL AUTOR:")), "")
        nota = cambios.split(":", 1)[1].strip() if cambios else ""
        n0 = len(self.man.assets)
        if sid == "hojas_referencia":
            self.referencias(nota, bool(cambios))
        else:
            self.resto()
        return f"{len(self.man.assets)} imágenes en el manifest ({len(self.man.assets) - n0:+d})"

    def referencias(self, nota: str, rehacer: bool) -> None:
        solo = None
        m = re.match(r"^\s*([a-z_][a-z0-9_]*)\s*:", nota)
        if m and self.art.character(m.group(1)):
            solo, nota = m.group(1), nota[m.end():]
        extra = nota.split("tags:", 1)[1].strip() if "tags:" in nota else ""
        for c in self.art.characters:
            image, rel = self._neutral_rel(c.id)
            if self._done(image) and not (rehacer and (solo is None or solo == c.id)):
                continue
            _, traje, exprs = self._tags(c.id)
            prompt = ", ".join(tags(self._look(c.id), traje, exprs.get(c.default_expr, ""), extra, SPRITE_TAGS))
            self._gen(image, rel, "char", self._job("personajes", prompt, EDAD_NEG + SPRITE_NEG, new_seed()))
            # Si cambia la referencia, las expresiones viejas ya no valen.
            self.man.assets = [a for a in self.man.assets
                               if not (a.image.startswith(f"{c.id} ") and a.image != image)]
            self._save()

    def resto(self) -> None:
        for c in self.art.characters:
            image0, rel0 = self._neutral_rel(c.id)
            if not self._done(image0):
                self.referencias("", False)
            raw0 = self.root / "assets" / "raw" / Path(rel0).name
            ref = next(a for a in self.man.assets if a.image == image0)
            _, traje, exprs = self._tags(c.id)
            base = self._look(c.id)
            for o in c.outfits:
                for e in c.expressions:
                    image = char_image(c.id, o, e)
                    if self._done(image):
                        continue
                    prompt = ", ".join(tags(base, traje, exprs.get(e, e), SPRITE_TAGS))
                    self._gen(image, f"images/chars/{c.id}/{c.id}_{o}_{e}.png", "char",
                              self._job("expresiones", prompt, EDAD_NEG + SPRITE_NEG, ref.seed or new_seed(),
                                        init=raw0 if raw0.exists() else None, denoise=0.55 if raw0.exists() else 1.0))
        for loc in self.art.locations:
            image = bg_image(loc.id)
            if not self._done(image):
                prompt = ", ".join(tags(loc.prompt, BG_TAGS))
                self._gen(image, f"images/bg/bg_{loc.id}.png", "bg",
                          self._job("fondos", prompt, BG_NEG, new_seed()))
        for cg in self.art.cgs:
            image = cg_image(cg.id)
            if not self._done(image):
                chars = [cid for cid in cg.chars if self.art.character(cid)]
                cuenta = _cuenta(" ".join(self._tags(cid)[0] for cid in chars), len(chars))
                looks = [adulto(self._tags(cid)[0]) for cid in chars]
                # Orden que entienden estos modelos: cuántos, la acción/lugar, y luego el aspecto.
                prompt = ", ".join(tags(cuenta, cg.prompt, *looks))
                self._gen(image, f"images/cg/cg_{cg.id}.png", "cg",
                          self._job("cgs", prompt, (EDAD_NEG if chars else "") + CG_NEG, new_seed()))


# ------------------------------------------------------------------ rehacer el arte

ARTE_PASOS = ("hojas_referencia", "gate_aspecto", "arte", "arte_pendiente", "build_final")


def rehacer_arte(root: Path, diseno: bool = False) -> list[str]:
    """Vuelve a dibujar todas las imágenes (p. ej. tras cambiar de checkpoint o de prompts).
    Las viejas no se borran: se mueven a assets/viejo_<fecha>/. Con diseno=True también
    se rehace el diseño del Director de Imagen (art_spec)."""
    root = Path(root)
    pp = root / "state" / "pipeline.json"
    p = Pipeline.load(pp)
    ids = (("art_spec", "presupuesto") if diseno else ()) + ARTE_PASOS
    hechos = []
    for s in p.steps:
        if s.id in ids and s.status != "skipped":
            s.status, s.attempts, s.errors = "pending", 0, []
            s.question = ""
            hechos.append(s.id)
    viejo = root / "assets" / f"viejo_{time.strftime('%Y%m%d_%H%M%S')}"
    for rel in ("assets/manifest.json", "assets/raw", "game/images/chars", "game/images/bg", "game/images/cg"):
        src = root / rel
        if src.exists():
            dst = viejo / rel.replace("/", "_")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    p.save(pp)
    return hechos


# ------------------------------------------------------------------ informe de la beta

def escribir_resumen(root: Path) -> Path:
    """reports/resumen_beta.md: tiempos, reintentos y fallos por rol. Es lo que hay que mirar
    (y pegarle a Claude) para saber dónde flojea la fábrica."""
    root = Path(root)
    st = root / "state"
    llm = [json.loads(x) for x in (st / "metricas.jsonl").read_text(encoding="utf-8").splitlines() if x] \
        if (st / "metricas.jsonl").exists() else []
    arte = [json.loads(x) for x in (st / "metricas_arte.jsonl").read_text(encoding="utf-8").splitlines() if x] \
        if (st / "metricas_arte.jsonl").exists() else []
    p = Pipeline.load(st / "pipeline.json")
    lines = [f"# Resumen de la beta: {root.name}", "", f"Generado {time.strftime('%Y-%m-%d %H:%M')}", ""]
    lines += ["## Texto (LLM) por rol", "", "| rol | llamadas | válidas | s medio | tokens prompt máx | cortadas |",
              "|---|---|---|---|---|---|"]
    roles: dict[str, list[dict]] = {}
    for x in llm:
        roles.setdefault(x["rol"], []).append(x)
    for rol, xs in roles.items():
        ok = sum(1 for x in xs if x["ok"])
        secs = sum(x.get("segundos_total", 0) for x in xs) / len(xs)
        tp = max((x.get("tokens_prompt") or 0) for x in xs)
        cut = sum(1 for x in xs if x.get("cortado"))
        lines.append(f"| {rol} | {len(xs)} | {ok} | {secs:.0f} | {tp} | {cut} |")
    errores = [x for x in llm if not x["ok"]]
    if errores:
        lines += ["", "## Errores de los agentes (los más recientes)", ""]
        lines += [f"- `{x['paso']}` intento {x['intento']}: {'; '.join(x['errores'])[:300]}" for x in errores[-25:]]
    if arte:
        tot = sum(a["segundos"] for a in arte)
        lines += ["", "## Imágenes", "", f"{len(arte)} generadas en {tot / 60:.1f} min "
                  f"(media {tot / len(arte):.0f}s). Recorte de sprites: "
                  f"{', '.join(sorted({a['recorte'] for a in arte if a.get('recorte')})) or '-'}"]
    lines += ["", "## Pipeline", "", "| paso | estado | intentos |", "|---|---|---|"]
    lines += [f"| {s.id} | {s.status} | {s.attempts} |" for s in p.steps if s.status != "skipped"]
    out = root / "reports" / "resumen_beta.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main_correr(root: Path, modo: str) -> int:
    fab = Fabrica(root, modo=modo)
    try:
        return fab.correr()
    finally:
        try:
            escribir_resumen(fab.root)
        except Exception as e:  # noqa: BLE001 - el resumen nunca debe tapar el resultado
            print(f"(no se pudo escribir el resumen: {e})", file=sys.stderr)
