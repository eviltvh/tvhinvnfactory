"""Chequeo de referencias (sin IA): lo primero que hace el Tester.

Busca todo lo que rompería el juego antes de llegar a Ren'Py: imágenes que el
Director de Imagen no pidió, saltos a labels que no existen, variables sin
declarar, funciones que no están en el catálogo, escenas inalcanzables.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Iterator, Literal

from .compiler import END_LABEL
from .project import Project
from .schemas import Beat, Chapter

KNOWN_TRANSITIONS = {"fade", "dissolve", "pixellate", "move", "moveinright", "moveinleft", "moveintop",
                     "moveinbottom", "moveoutright", "moveoutleft", "ease", "zoomin", "zoomout",
                     "vpunch", "hpunch", "blinds", "squares", "wipeleft", "wiperight", "wipeup",
                     "wipedown", "slideleft", "slideright", "irisin", "irisout", "flash"}
KNOWN_POSITIONS = {"left", "right", "center", "truecenter", "topleft", "topright", "top",
                   "offscreenleft", "offscreenright", "default"}
ALLOWED_NAMES = {"True", "False", "None", "factory_testing", "len", "min", "max", "abs"}
RESERVED_LABELS = {"start", END_LABEL, "main_menu", "splashscreen", "after_load", "quit"}
MAX_SAY_CHARS = 300        # más largo no cabe bien en la caja de texto
MAX_CHOICE_CHARS = 70
DEFAULT_MAX_IMAGES = 200   # presupuesto de imágenes por novela (se cambia en proyecto.toml [limites])


@dataclass
class Issue:
    level: Literal["error", "warning"]
    where: str
    msg: str

    def __str__(self) -> str:
        tag = "ERROR" if self.level == "error" else "aviso"
        return f"[{tag}] {self.where}: {self.msg}"


def custom_labels(project: Project) -> set[str]:
    labels = set()
    if project.custom_rpy_dir.is_dir():
        for f in project.custom_rpy_dir.rglob("*.rpy"):
            labels |= set(re.findall(r"^\s*label\s+([A-Za-z_]\w*)", f.read_text(encoding="utf-8"), re.M))
    return labels


def condition_names(expr: str) -> set[str]:
    tree = ast.parse(expr, mode="eval")
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def _walk(beats: list[Beat], where: str) -> Iterator[tuple[Beat, str]]:
    for i, b in enumerate(beats):
        w = f"{where} beat {i + 1}"
        yield b, w
        if b.kind == "if":
            yield from _walk(b.then, w + " (then)")
            yield from _walk(b.else_ or [], w + " (else)")


def _jumps(beats: list[Beat]) -> set[str]:
    out = set()
    for b, _ in _walk(beats, ""):
        if b.jump:
            out.add(b.jump)
        if b.si_falla:
            out.add(b.si_falla)
        for ch in b.menu or []:
            if ch.jump:
                out.add(ch.jump)
    return out


def check_project(project: Project) -> list[Issue]:
    issues: list[Issue] = []
    err = lambda w, m: issues.append(Issue("error", w, m))  # noqa: E731
    warn = lambda w, m: issues.append(Issue("warning", w, m))  # noqa: E731

    art = project.art
    locations = {loc.id for loc in art.locations}
    cgs = {c.id for c in art.cgs}
    chars = {c.id: c for c in art.characters}
    variables = set(project.bible.variables)
    clabels = custom_labels(project)

    for ending in project.bible.endings:
        if not any(sc.label == ending for ch in project.chapters for sc in ch.scenes):
            err("bible.endings", f"el final '{ending}' no es el label de ninguna escena")

    if not project.chapters:
        err("plan/chapters", "no hay capítulos")
        return issues

    nums = [ch.chapter for ch in project.chapters]
    if len(set(nums)) != len(nums):
        err("plan/chapters", f"números de capítulo repetidos: {nums}")
    elif nums != list(range(1, len(nums) + 1)):
        warn("plan/chapters", f"los capítulos no van de 1 a {len(nums)} seguidos: {nums}")

    # Presupuesto de arte: que la noche de generación termine.
    from .compiler import expected_images
    n_images = len(expected_images(art))
    max_images = int(project.config.get("limites", {}).get("max_imagenes", DEFAULT_MAX_IMAGES))
    if n_images > max_images:
        err("art_spec", f"pide {n_images} imágenes y el presupuesto es {max_images}: "
                        "reduce trajes/expresiones o sube [limites] max_imagenes")

    # Manifest de los Artistas
    from .compiler import pies_images
    expected_names = {name for name, _, _ in expected_images(art)} | {name for name, _ in pies_images(art)}
    for a in project.manifest.assets:
        if a.image not in expected_names:
            warn("assets/manifest.json", f"'{a.image}' no está en art_spec (sobra o el id cambió)")
        elif a.status == "done" and not (project.game_dir / a.file).exists():
            warn("assets/manifest.json", f"'{a.image}' marcada como hecha pero falta {a.file}")

    # Labels únicos
    labels: dict[str, str] = {}
    for ch in project.chapters:
        for sc in ch.scenes:
            w = f"cap {ch.chapter}"
            if sc.label in RESERVED_LABELS:
                err(w, f"el label '{sc.label}' está reservado")
            if sc.label in labels:
                err(w, f"label '{sc.label}' repetido (ya existe en {labels[sc.label]})")
            if sc.label in clabels:
                err(w, f"label '{sc.label}' choca con uno de custom/rpy")
            labels[sc.label] = w
            if not sc.label.startswith(f"ch{ch.chapter}_"):
                warn(w, f"el label '{sc.label}' debería empezar por 'ch{ch.chapter}_' para evitar choques")
    valid_targets = set(labels) | clabels | {END_LABEL}

    for cg in art.cgs:
        for c in cg.chars:
            if c not in chars:
                err(f"art_spec cg {cg.id}", f"personaje desconocido '{c}'")

    def check_vars(names: set[str], w: str) -> None:
        for n in names - variables - ALLOWED_NAMES:
            err(w, f"variable '{n}' no declarada en bible.variables")

    for ch in project.chapters:
        for sc in ch.scenes:
            for b, w in _walk(sc.beats, f"cap {ch.chapter} / {sc.label}"):
                k = b.kind
                if b.transition and b.transition not in KNOWN_TRANSITIONS:
                    warn(w, f"transición '{b.transition}' no es estándar (debe definirse en custom/rpy)")
                if k == "scene" and b.scene not in locations:
                    err(w, f"lugar '{b.scene}' no está en art_spec.locations")
                elif k == "cg" and b.cg not in cgs:
                    err(w, f"CG '{b.cg}' no está en art_spec.cgs")
                elif k in ("show", "hide", "say"):
                    cid = getattr(b, k)
                    if k == "say" and cid in ("", "narrator"):
                        if len(b.text) > MAX_SAY_CHARS:
                            warn(w, f"línea de {len(b.text)} caracteres: pártela en varias (máx. {MAX_SAY_CHARS})")
                        if b.expr or b.outfit:
                            warn(w, "el narrador no tiene expresión ni traje")
                        continue
                    c = chars.get(cid)
                    if c is None:
                        err(w, f"personaje '{cid}' no está en art_spec.characters")
                        continue
                    if b.outfit and b.outfit not in c.outfits:
                        err(w, f"'{cid}' no tiene el traje '{b.outfit}' (tiene {c.outfits})")
                    if b.expr and b.expr not in c.expressions:
                        err(w, f"'{cid}' no tiene la expresión '{b.expr}' (tiene {c.expressions})")
                    if k == "say" and len(b.text) > MAX_SAY_CHARS:
                        warn(w, f"línea de {len(b.text)} caracteres: pártela en varias (máx. {MAX_SAY_CHARS})")
                    if b.at and b.at not in KNOWN_POSITIONS:
                        warn(w, f"posición '{b.at}' no es estándar (debe definirse en custom/rpy)")
                elif k in ("set", "add"):
                    check_vars(set(getattr(b, k)), w)
                elif k == "if":
                    try:
                        check_vars(condition_names(b.if_), w)
                    except SyntaxError:
                        err(w, f"condición inválida: {b.if_!r}")
                elif k == "menu":
                    texts = [c.text for c in b.menu]
                    if len(set(texts)) != len(texts):
                        err(w, "dos opciones del menú tienen el mismo texto")
                    if len(b.menu) == 1:
                        warn(w, "menú con una sola opción: no es una decisión real")
                    for t in texts:
                        if len(t) > MAX_CHOICE_CHARS:
                            warn(w, f"opción demasiado larga ({len(t)} caracteres): '{t[:30]}...'")
                    for c in b.menu:
                        check_vars(set(c.set) | set(c.add), w)
                        if c.condition:
                            try:
                                check_vars(condition_names(c.condition), w)
                            except SyntaxError:
                                err(w, f"condición inválida: {c.condition!r}")
                elif k == "call":
                    entry = project.catalog.get(b.call)
                    if entry is None:
                        err(w, f"función '{b.call}' no está en custom/catalog.yaml")
                    else:
                        for e in entry.check_args(b.args):
                            err(w, f"{b.call}: {e}")
                        if b.si_falla and entry.returns != "bool":
                            err(w, f"{b.call} no devuelve bool, no se puede usar si_falla")
                        if entry.kind == "label" and b.call not in clabels:
                            err(w, f"el label '{b.call}' no está definido en custom/rpy")
                elif k == "music" and b.music != "stop":
                    if not (project.game_dir / "audio" / f"{b.music}.ogg").exists():
                        warn(w, f"falta game/audio/{b.music}.ogg")
                elif k == "rpy":
                    warn(w, "bloque Ren'Py libre: solo lo validan el lint y los testcases")
            for target in _jumps(sc.beats):
                if target not in valid_targets:
                    err(f"cap {ch.chapter} / {sc.label}", f"salto a label inexistente '{target}'")

    # Escenas inalcanzables
    order = [sc for ch in project.chapters for sc in ch.scenes]
    from .compiler import _terminates
    edges: dict[str, set[str]] = {}
    for i, sc in enumerate(order):
        e = _jumps(sc.beats)
        if not _terminates(sc.beats) and i + 1 < len(order):
            e.add(order[i + 1].label)
        edges[sc.label] = e
    seen, stack = set(), [order[0].label]
    while stack:
        lbl = stack.pop()
        if lbl in seen or lbl not in edges:
            continue
        seen.add(lbl)
        stack.extend(edges[lbl])
    for sc in order:
        if sc.label not in seen:
            warn(sc.label, "escena inalcanzable desde el inicio")
    return issues


def chapter_of(project: Project, label: str) -> Chapter | None:
    return next((ch for ch in project.chapters if any(s.label == label for s in ch.scenes)), None)


def missing_art(project: Project) -> list[dict]:
    """Imágenes que los Coders usan y el Director de Imagen no pidió.

    En vez de solo fallar, el Tester las apunta en reports/art_requests.json y el paso
    'arte_pendiente' las genera (con la aprobación del Director de Imagen).
    """
    chars = {c.id: c for c in project.art.characters}
    locations = {loc.id for loc in project.art.locations}
    cgs = {c.id for c in project.art.cgs}
    req: dict[str, dict] = {}
    for ch in project.chapters:
        for sc in ch.scenes:
            for b, w in _walk(sc.beats, f"cap {ch.chapter} / {sc.label}"):
                if b.kind == "scene" and b.scene not in locations:
                    req.setdefault(f"bg {b.scene}", {"tipo": "lugar", "id": b.scene, "usado_en": []})["usado_en"].append(w)
                elif b.kind == "cg" and b.cg not in cgs:
                    req.setdefault(f"cg {b.cg}", {"tipo": "cg", "id": b.cg, "usado_en": []})["usado_en"].append(w)
                elif b.kind in ("show", "say") and getattr(b, b.kind) in chars:
                    c = chars[getattr(b, b.kind)]
                    if b.expr and b.expr not in c.expressions:
                        req.setdefault(f"{c.id} expr {b.expr}", {"tipo": "expresion", "personaje": c.id,
                                                                 "id": b.expr, "usado_en": []})["usado_en"].append(w)
                    if b.outfit and b.outfit not in c.outfits:
                        req.setdefault(f"{c.id} outfit {b.outfit}", {"tipo": "traje", "personaje": c.id,
                                                                     "id": b.outfit, "usado_en": []})["usado_en"].append(w)
    return list(req.values())
