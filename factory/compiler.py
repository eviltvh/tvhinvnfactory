"""Compilador determinista: JSON de capítulos -> archivos .rpy.

Lo repetitivo (diálogo, sprites, menús, saltos) sale de aquí. Lo que quieras escribir
a mano tiene tres caminos que el compilador respeta:

1. custom/rpy/*.rpy se copia tal cual a game/custom/.
2. Beats {"call": ...} usan las funciones de custom/catalog.yaml, y {"rpy": ...} mete Ren'Py crudo.
3. En un .rpy generado, lo que esté entre `# factory: keep <nombre>` y `# factory: end <nombre>`
   se conserva al regenerar, debajo del mismo label. Un archivo cuya primera línea
   contenga `# factory: keep-file` no se vuelve a escribir nunca.
"""
from __future__ import annotations

import re
import shutil
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .project import Project
from .schemas import ArtSpec, Beat, Chapter

GEN_DIR = "factory_gen"
END_LABEL = "factory_the_end"
HEADER = ("# GENERADO POR LA FÁBRICA. Se sobrescribe al regenerar.\n"
          "# Para conservar cambios usa bloques '# factory: keep <nombre>' ... '# factory: end <nombre>'.\n")
KEEP_FILE = "# factory: keep-file"
IND = "    "


# ------------------------------------------------------------------ nombres de imagen

def char_image(cid: str, outfit: str, expr: str) -> str:
    return f"{cid} {outfit} {expr}"


def bg_image(lid: str) -> str:
    return f"bg {lid}"


def cg_image(cgid: str) -> str:
    return f"cg {cgid}"


def expected_images(art: ArtSpec) -> list[tuple[str, str, str]]:
    """(nombre de imagen, tipo, texto del relleno) de todas las imágenes que pide el Director de Imagen."""
    out = []
    for c in art.characters:
        for o in c.outfits:
            for e in c.expressions:
                out.append((char_image(c.id, o, e), "char", f"{c.name}\\n{o} · {e}"))
    for loc in art.locations:
        out.append((bg_image(loc.id), "bg", f"Fondo: {loc.id}"))
    for cg in art.cgs:
        out.append((cg_image(cg.id), "cg", f"CG: {cg.id}"))
    return out


def rstr(text: str) -> str:
    """Cadena Ren'Py entre comillas. Escapa la interpolación [ ] pero deja las etiquetas {b} {i}."""
    t = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("[", "[[")
    return f'"{t}"'


def pyval(v) -> str:
    return repr(v)


# ------------------------------------------------------------------ archivos de apoyo

# ------------------------------------------------------------------ pies

PIES = ("humanoide", "animal")
PIES_MARK = "# factory: pies"


def pies_tag(cid: str) -> str:
    return f"pies_{cid}"


def pies_images(art: ArtSpec) -> list[tuple[str, str]]:
    """(nombre de imagen, variante) de los pies de cada personaje: 'pies_lia animal', 'pies_lia humanoide'."""
    return [(f"{pies_tag(c.id)} {v}", v) for c in art.characters for v in PIES]


def _draw_pies_placeholders(dest_dir: Path) -> bool:
    """Dibuja los dos pies de relleno (pata con almohadillas / pie de cinco dedos). False si no hay Pillow."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    skin, pad, line = (246, 214, 190, 255), (232, 130, 150, 255), (90, 60, 50, 255)
    for name, draw_fn in (("animal", "paw"), ("humanoide", "foot")):
        path = dest_dir / f"pies_{name}.png"
        if path.exists():
            continue
        img = Image.new("RGBA", (240, 130), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for ox in (10, 130):     # dos pies
            if draw_fn == "paw":
                d.ellipse((ox + 15, 50, ox + 95, 120), fill=skin, outline=line, width=3)
                d.ellipse((ox + 30, 68, ox + 80, 110), fill=pad)                        # almohadilla grande
                for i, (x, y) in enumerate([(ox + 8, 38), (ox + 30, 18), (ox + 58, 18), (ox + 80, 38)]):
                    d.ellipse((x, y, x + 24, y + 26), fill=skin, outline=line, width=3)
                    d.ellipse((x + 6, y + 7, x + 18, y + 19), fill=pad)                 # almohadillas de dedos
            else:
                d.rounded_rectangle((ox + 20, 40, ox + 90, 122), radius=30, fill=skin, outline=line, width=3)
                for i, (x, r) in enumerate([(ox + 18, 13), (ox + 40, 10), (ox + 56, 9), (ox + 70, 8), (ox + 83, 7)]):
                    d.ellipse((x, 38 - r, x + 2 * r, 38 + r), fill=skin, outline=line, width=2)   # cinco dedos
        img.save(path)
    return True


def gen_pies(project: Project) -> str:
    """Preferencia de pies y las dos variantes por personaje.

    Elección: UNA preferencia global (persistent.factory_pies) con tres valores:
    "personaje" (por defecto: cada uno usa el `pies` de art_spec.json), "humanoide" o "animal"
    (fuerzan a todos). Es lo más simple que funciona: un solo selector en Opciones, se guarda
    entre partidas como el resto de preferencias, y "personaje" sigue siempre art_spec.json,
    así que si cambias `pies` allí y recompilas, la variante que se ve cambia con él.
    """
    done = {a.image: a.file for a in project.manifest.assets if a.status == "done"}
    have_png = _draw_pies_placeholders(project.game_dir / GEN_DIR)
    mapping = {c.id: c.pies for c in project.art.characters}
    lines = [HEADER, textwrap.dedent(gen_pies.__doc__).strip().replace("\n", "\n# ").join(["# ", ""]), "",
             'default persistent.factory_pies = "personaje"',
             f"define factory_pies_personaje = {mapping!r}", "",
             "init python:",
             "    def factory_pies_de(cid):",
             '        modo = persistent.factory_pies',
             '        if modo in ("humanoide", "animal"):',
             "            return modo",
             '        return factory_pies_personaje.get(cid, "humanoide")', ""]
    for c in project.art.characters:
        for v in PIES:
            name = f"{pies_tag(c.id)} {v}"
            f = done.get(name)
            if f and (project.game_dir / f).exists():
                lines.append(f'image {name} = "{f}"')
            elif have_png:
                lines.append(f'image {name} = "{GEN_DIR}/pies_{v}.png"')
            else:
                label = "PATAS\\n(almohadillas)" if v == "animal" else "PIES\\n(cinco dedos)"
                lines.append(f'image {name} = Fixed(Solid("#f6d6be"), Text("{label}", size=22, color="#000", '
                             f'text_align=0.5, align=(0.5, 0.5)), xysize=(240, 130))')
        tag = pies_tag(c.id)
        lines.append(f'image {tag} = ConditionSwitch("factory_pies_de({c.id!r}) == \'animal\'", "{tag} animal", '
                     f'"True", "{tag} humanoide")')
    lines += ["", "# Selector en Opciones. La fábrica mete `use factory_pies_pref` en screen preferences.",
              "screen factory_pies_pref():",
              "    vbox:",
              '        style_prefix "radio"',
              '        label _("Pies")',
              '        textbutton _("Según personaje") action SetField(persistent, "factory_pies", "personaje")',
              '        textbutton _("Humanoides") action SetField(persistent, "factory_pies", "humanoide")',
              '        textbutton _("Animales") action SetField(persistent, "factory_pies", "animal")']
    return "\n".join(lines) + "\n"


def patch_preferences(game: Path) -> Optional[str]:
    """Añade el selector de pies a screen preferences de game/screens.rpy (una sola vez).

    Se engancha en el comentario que la plantilla de Ren'Py deja para preferencias propias.
    Devuelve un aviso si no se pudo."""
    screens = game / "screens.rpy"
    if not screens.exists():
        return "no hay game/screens.rpy: el selector de pies no sale en Opciones (configura la plantilla de Ren'Py)"
    text = screens.read_text(encoding="utf-8")
    if PIES_MARK in text:
        return None
    lines = text.splitlines(keepends=True)
    in_prefs = False
    for i, line in enumerate(lines):
        if line.startswith("screen preferences"):
            in_prefs = True
        elif in_prefs and line.startswith("screen "):
            break
        elif in_prefs and "Additional vboxes" in line:
            j = i
            while j + 1 < len(lines) and lines[j + 1].lstrip().startswith("##"):
                j += 1
            indent = line[: len(line) - len(line.lstrip())]
            lines.insert(j + 1, f"\n{indent}use factory_pies_pref  {PIES_MARK}\n")
            screens.write_text("".join(lines), encoding="utf-8")
            return None
    return ("no encontré dónde poner el selector de pies en screen preferences: añade a mano "
            f"`use factory_pies_pref  {PIES_MARK}` junto a las demás preferencias")


def gen_images(project: Project) -> str:
    done = {a.image: a.file for a in project.manifest.assets if a.status == "done"}
    colors = {c.id: c.color for c in project.art.characters}
    lines = [HEADER, "# Imágenes: las que faltan se dibujan como relleno para que el juego sea jugable.\n"]
    for name, kind, label in expected_images(project.art):
        f = done.get(name)
        if kind == "char":
            # El sprite lleva encima sus pies (image pies_<id>), que cambian según la preferencia.
            feet = f'Transform("{pies_tag(name.split()[0])}", xalign=0.5, yalign=1.0)'
            if f and (project.game_dir / f).exists():
                lines.append(f'image {name} = Fixed("{f}", {feet}, fit_first=True)')
            else:
                color = colors.get(name.split()[0], "#888888")
                lines.append(
                    f'image {name} = Fixed(Solid("{color}", xysize=(420, 720)), '
                    f'Text("{label}", size=34, color="#000", text_align=0.5, align=(0.5, 0.5)), '
                    f'{feet}, xysize=(420, 720), xalign=0.5, yalign=1.0)')
        elif f and (project.game_dir / f).exists():
            lines.append(f'image {name} = "{f}"')
        else:
            bgcol = "#2b3a55" if kind == "bg" else "#553355"
            lines.append(f'image {name} = Fixed(Solid("{bgcol}"), '
                         f'Text("{label}", size=48, color="#fff", align=(0.5, 0.5)))')
    return "\n".join(lines) + "\n"


def gen_characters(project: Project) -> str:
    lines = [HEADER]
    for c in project.art.characters:
        lines.append(f'define {c.id} = Character({rstr(c.name)}, color="{c.color}", image="{c.id}")')
    return "\n".join(lines) + "\n"


def gen_variables(project: Project) -> str:
    lines = [HEADER, "# True mientras corren los testcases: tus minijuegos pueden saltarse con esto.",
             "default factory_testing = False"]
    for name, value in project.bible.variables.items():
        lines.append(f"default {name} = {pyval(value)}")
    return "\n".join(lines) + "\n"


def gen_start(project: Project) -> str:
    first = project.chapters[0].scenes[0].label if project.chapters else END_LABEL
    return (f"{HEADER}\nlabel start:\n{IND}jump {first}\n\n"
            f"label {END_LABEL}:\n{IND}\"FIN\"\n{IND}return\n")


# ------------------------------------------------------------------ capítulos

@dataclass
class _State:
    attrs: dict[str, tuple[str, str]] = field(default_factory=dict)  # personaje -> (traje, expresión)
    on_screen: set[str] = field(default_factory=set)

    def copy(self) -> "_State":
        return _State(dict(self.attrs), set(self.on_screen))


def _terminates(beats: list[Beat]) -> bool:
    if not beats:
        return False
    last = beats[-1]
    k = last.kind
    if k in ("jump", "end"):
        return True
    if k == "menu":
        return all(ch.jump for ch in last.menu)
    if k == "if":
        return bool(last.else_) and _terminates(last.then) and _terminates(last.else_)
    return False


class ChapterCompiler:
    def __init__(self, project: Project):
        self.p = project

    def _attrs(self, st: _State, cid: str) -> tuple[str, str]:
        if cid not in st.attrs:
            c = self.p.art.character(cid)
            st.attrs[cid] = (c.default_outfit, c.default_expr) if c else ("default", "neutral")
        return st.attrs[cid]

    def _show_line(self, st: _State, cid: str, at: Optional[str] = None) -> str:
        o, e = self._attrs(st, cid)
        line = f"show {char_image(cid, o, e)}"
        if at:
            line += f" at {at}"
        return line

    def beats(self, beats: list[Beat], st: _State, depth: int) -> list[str]:
        out: list[str] = []
        pad = IND * depth
        for b in beats:
            k = b.kind
            with_ = f" with {b.transition}" if b.transition else ""
            if k == "scene":
                st.on_screen.clear()
                out.append(f"{pad}scene {bg_image(b.scene)}{with_}")
            elif k == "cg":
                st.on_screen.clear()
                out.append(f"{pad}scene {cg_image(b.cg)}{with_}")
            elif k == "show":
                o, e = self._attrs(st, b.show)
                st.attrs[b.show] = (b.outfit or o, b.expr or e)
                st.on_screen.add(b.show)
                out.append(f"{pad}{self._show_line(st, b.show, b.at)}{with_}")
            elif k == "hide":
                st.on_screen.discard(b.hide)
                out.append(f"{pad}hide {b.hide}{with_}")
            elif k == "say":
                speaker = b.say if b.say not in ("", "narrator") else None
                if speaker and (b.expr or b.outfit):
                    o, e = self._attrs(st, speaker)
                    st.attrs[speaker] = (b.outfit or o, b.expr or e)
                    if speaker in st.on_screen:
                        out.append(f"{pad}{self._show_line(st, speaker)}")
                out.append(f"{pad}{speaker + ' ' if speaker else ''}{rstr(b.text)}")
            elif k == "menu":
                out.append(f"{pad}menu:")
                for ch in b.menu:
                    cond = f" if {ch.condition}" if ch.condition else ""
                    out.append(f"{pad}{IND}{rstr(ch.text)}{cond}:")
                    body = [f"$ {n} = {pyval(v)}" for n, v in ch.set.items()]
                    body += [f"$ {n} += {pyval(v)}" for n, v in ch.add.items()]
                    if ch.jump:
                        body.append(f"jump {ch.jump}")
                    for line in body or ["pass"]:
                        out.append(f"{pad}{IND * 2}{line}")
            elif k == "set":
                out += [f"{pad}$ {n} = {pyval(v)}" for n, v in b.set.items()]
            elif k == "add":
                out += [f"{pad}$ {n} += {pyval(v)}" for n, v in b.add.items()]
            elif k == "if":
                out.append(f"{pad}if {b.if_}:")
                out += self.beats(b.then, st.copy(), depth + 1)
                if b.else_:
                    out.append(f"{pad}else:")
                    out += self.beats(b.else_, st.copy(), depth + 1)
            elif k == "jump":
                out.append(f"{pad}jump {b.jump}")
            elif k == "call":
                args = ", ".join(f"{n}={pyval(v)}" for n, v in b.args.items())
                entry = self.p.catalog.get(b.call)
                if entry is None or entry.kind == "label":
                    out.append(f"{pad}call {b.call}({args})")
                    result = "_return"
                else:
                    if b.si_falla:
                        out.append(f"{pad}$ _factory_r = {b.call}({args})")
                        result = "_factory_r"
                    else:
                        out.append(f"{pad}$ {b.call}({args})")
                        result = None
                if b.si_falla and result:
                    out.append(f"{pad}if not {result}:")
                    out.append(f"{pad}{IND}jump {b.si_falla}")
            elif k == "music":
                if b.music == "stop":
                    out.append(f"{pad}stop music fadeout 1.0")
                else:
                    out.append(f'{pad}play music "audio/{b.music}.ogg" fadein 1.0')
            elif k == "pause":
                out.append(f"{pad}pause {b.pause}")
            elif k == "rpy":
                raw = textwrap.dedent(b.rpy).strip("\n")
                out += [f"{pad}{line}" if line.strip() else "" for line in raw.splitlines()]
            elif k == "end":
                out.append(f"{pad}jump {END_LABEL}")
        return out

    def chapter(self, ch: Chapter, next_label: str) -> str:
        st = _State()
        lines = [HEADER, f"# Capítulo {ch.chapter}: {ch.title}\n"]
        for i, sc in enumerate(ch.scenes):
            lines.append(f"label {sc.label}:")
            body = self.beats(sc.beats, st, 1)
            if not _terminates(sc.beats):
                nxt = ch.scenes[i + 1].label if i + 1 < len(ch.scenes) else next_label
                body.append(f"{IND}jump {nxt}")
            lines += body or [f"{IND}pass"]
            lines.append("")
        return "\n".join(lines)


# ------------------------------------------------------------------ bloques keep

_KEEP_RE = re.compile(r"^\s*#\s*factory:\s*keep\s+([\w-]+)\s*$")
_END_RE = re.compile(r"^\s*#\s*factory:\s*end\s+([\w-]+)\s*$")
_LABEL_RE = re.compile(r"^label\s+([A-Za-z_][\w.]*)")


def extract_keep_blocks(text: str) -> list[tuple[Optional[str], str, list[str]]]:
    """Devuelve (label ancla, nombre, líneas) de cada bloque keep."""
    blocks, anchor, current, name = [], None, None, None
    for line in text.splitlines():
        if current is None:
            m = _LABEL_RE.match(line)
            if m:
                anchor = m.group(1)
            m = _KEEP_RE.search(line)
            if m:
                name, current = m.group(1), [line]
        else:
            current.append(line)
            m = _END_RE.search(line)
            if m and m.group(1) == name:
                blocks.append((anchor, name, current))
                current = None
    return blocks


def merge_keep_blocks(new_text: str, old_text: str) -> tuple[str, list[str]]:
    """Reinserta los bloques keep del archivo viejo debajo de su label. Devuelve (texto, huérfanos)."""
    blocks = extract_keep_blocks(old_text)
    if not blocks:
        return new_text, []
    by_anchor: dict[Optional[str], list[list[str]]] = {}
    for anchor, _, lines in blocks:
        by_anchor.setdefault(anchor, []).append(lines)
    out, placed = [], set()
    for line in new_text.splitlines():
        out.append(line)
        m = _LABEL_RE.match(line)
        if m and m.group(1) in by_anchor:
            for blk in by_anchor[m.group(1)]:
                out.extend(blk)
            placed.add(m.group(1))
    orphans = [name for anchor, name, _ in blocks if anchor not in placed]
    return "\n".join(out) + "\n", orphans


# ------------------------------------------------------------------ escritura

@dataclass
class CompileResult:
    written: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _write(path: Path, text: str, res: CompileResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if old.splitlines()[:1] and KEEP_FILE in old.splitlines()[0]:
            res.skipped.append(path)
            return
        text, orphans = merge_keep_blocks(text, old)
        if orphans:
            orphan_file = path.with_suffix(".huerfanos.txt")
            orphan_file.write_text(old, encoding="utf-8")
            res.warnings.append(f"{path.name}: bloques keep sin label donde ponerlos: {orphans}. "
                                f"Copia del archivo viejo en {orphan_file.name}")
    path.write_text(text, encoding="utf-8")
    res.written.append(path)


def _copy_template(project: Project, res: CompileResult) -> None:
    tpl = project.renpy_template()
    game = project.game_dir
    if tpl is None:
        if not (game / "screens.rpy").exists():
            res.warnings.append("game/ no tiene screens.rpy. Crea un proyecto vacío con el launcher de Ren'Py y "
                                "pon su ruta en proyecto.toml ([renpy] template = ...) para copiar gui y screens.")
        return
    src = tpl / "game" if (tpl / "game").is_dir() else tpl
    for f in src.rglob("*"):
        rel = f.relative_to(src)
        if f.is_dir() or rel.name in ("script.rpy",) or rel.suffix in (".rpyc", ".rpymc") \
                or rel.parts[0] in ("saves", "cache", "tl"):
            continue
        dest = game / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)


def compile_project(project: Project) -> CompileResult:
    res = CompileResult()
    game = project.game_dir
    game.mkdir(parents=True, exist_ok=True)
    _copy_template(project, res)
    gen = game / GEN_DIR
    _write(gen / "pies.rpy", gen_pies(project), res)
    _write(gen / "images.rpy", gen_images(project), res)
    warn = patch_preferences(game)
    if warn:
        res.warnings.append(warn)
    _write(gen / "characters.rpy", gen_characters(project), res)
    _write(gen / "variables.rpy", gen_variables(project), res)
    _write(gen / "start.rpy", gen_start(project), res)
    cc = ChapterCompiler(project)
    for i, ch in enumerate(project.chapters):
        nxt = project.chapters[i + 1].scenes[0].label if i + 1 < len(project.chapters) else END_LABEL
        _write(gen / f"chapter_{ch.chapter}.rpy", cc.chapter(ch, nxt), res)
    # Tu código propio: custom/rpy -> game/custom (la fuente de verdad es custom/rpy).
    if project.custom_rpy_dir.is_dir():
        for f in project.custom_rpy_dir.rglob("*.rpy"):
            dest = game / "custom" / f.relative_to(project.custom_rpy_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            res.written.append(dest)
    return res
