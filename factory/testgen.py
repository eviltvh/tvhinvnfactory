"""Genera testcases de Ren'Py que recorren cada rama de cada capítulo.

Simula la historia con las variables de bible.json: en cada menú se bifurca por
cada opción disponible, evalúa los `if`, y apunta qué opciones hay que pulsar.
Con eso escribe game/tests/factory_tests.rpy:

    testsuite factory_capitulo_1:
        testcase ruta_1:
            run Start("factory_test_ch1_e0")
            advance until screen "choice"
            click "Disculparse"
            advance until label ch2_inicio

Las funciones propias (call) se asumen exitosas: durante los tests
`factory_testing` vale True y tus minijuegos pueden devolver True al instante.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

from .compiler import END_LABEL, HEADER, IND, rstr
from .project import Project
from .schemas import Beat

MAX_PATHS_PER_ENTRY = 32
MAX_ENTRIES_PER_CHAPTER = 4
MAX_LABEL_VISITS = 3


@dataclass
class Path_:
    env: dict
    choices: list[str] = field(default_factory=list)
    visits: dict[str, int] = field(default_factory=dict)
    last: str = ""

    def fork(self) -> "Path_":
        return Path_(dict(self.env), list(self.choices), dict(self.visits), self.last)


def _eval(expr: str, env: dict) -> bool:
    return bool(eval(expr, {"__builtins__": {}, "len": len, "min": min, "max": max, "abs": abs}, env))


class Simulator:
    def __init__(self, project: Project):
        self.p = project
        self.order = [sc for ch in project.chapters for sc in ch.scenes]
        self.scene = {sc.label: sc for sc in self.order}
        self.next_label = {sc.label: (self.order[i + 1].label if i + 1 < len(self.order) else END_LABEL)
                           for i, sc in enumerate(self.order)}
        self.problems: list[str] = []

    def _beats(self, beats: list[Beat], i: int, path: Path_) -> Iterator[tuple[Path_, str, Optional[str]]]:
        """Produce (camino, resultado, label). Resultado: next | jump | end | stop."""
        while i < len(beats):
            b = beats[i]
            k = b.kind
            if k == "set":
                path.env.update(b.set)
            elif k == "add":
                for n, v in b.add.items():
                    path.env[n] = path.env.get(n, 0) + v
            elif k == "jump":
                yield path, "jump", b.jump
                return
            elif k == "end":
                yield path, "end", None
                return
            elif k == "if":
                branch = b.then if _eval(b.if_, path.env) else (b.else_ or [])
                for sub, res, lbl in self._beats(branch, 0, path.fork()):
                    if res == "next":
                        yield from self._beats(beats, i + 1, sub)
                    else:
                        yield sub, res, lbl
                return
            elif k == "menu":
                options = [c for c in b.menu if not c.condition or _eval(c.condition, path.env)]
                if not options:
                    self.problems.append(f"menú sin opciones disponibles con variables {path.env}")
                    yield path, "stop", None
                    return
                for c in options:
                    sub = path.fork()
                    sub.choices.append(c.text)
                    sub.env.update(c.set)
                    for n, v in c.add.items():
                        sub.env[n] = sub.env.get(n, 0) + v
                    if c.jump:
                        yield sub, "jump", c.jump
                    else:
                        yield from self._beats(beats, i + 1, sub)
                return
            # scene, show, say, call (se asume éxito), rpy, música...: no cambian el flujo simulado
            i += 1
        yield path, "next", None

    def run(self, label: str, path: Path_, stop_at: set[str]) -> Iterator[tuple[Path_, str]]:
        """Sigue la historia desde `label` hasta llegar a un label de `stop_at`. Produce (camino, label final)."""
        if label in stop_at or label == END_LABEL:
            yield path, label
            return
        if label not in self.scene:
            yield path, label  # label de custom/rpy: la simulación para aquí
            return
        path.last = label
        path.visits[label] = path.visits.get(label, 0) + 1
        if path.visits[label] > MAX_LABEL_VISITS:
            self.problems.append(f"posible bucle infinito pasando por '{label}'")
            return
        for sub, res, lbl in self._beats(self.scene[label].beats, 0, path):
            if res == "next":
                yield from self.run(self.next_label[label], sub, stop_at)
            elif res == "jump":
                yield from self.run(lbl, sub, stop_at)
            elif res == "end":
                yield sub, END_LABEL


@dataclass
class ChapterPlan:
    chapter: int
    entry_label: str
    exit_labels: set[str]
    entries: list[dict]                          # variables al entrar al capítulo
    routes: list[tuple[int, list[str], str]]     # (entrada, opciones, label final)


def plan_tests(project: Project) -> tuple[list[ChapterPlan], list[str]]:
    sim = Simulator(project)
    chapter_starts = [ch.scenes[0].label for ch in project.chapters]
    defaults = dict(project.bible.variables, factory_testing=True)

    # 1) Variables con las que se llega a cada capítulo (desde una partida completa).
    entries: dict[str, list[dict]] = {lbl: [] for lbl in chapter_starts}
    entries[chapter_starts[0]].append(dict(defaults))
    for idx, start in enumerate(chapter_starts[:-1]):
        nxt = chapter_starts[idx + 1]
        for env in entries[start]:
            for path, end in sim.run(start, Path_(dict(env)), {nxt}):
                if end == nxt and path.env not in entries[nxt] and len(entries[nxt]) < MAX_ENTRIES_PER_CHAPTER:
                    entries[nxt].append(dict(path.env))

    # Finales alcanzables desde una partida completa.
    reached_endings = set()
    last_start = chapter_starts[-1]
    for env in entries[last_start]:
        for path, end in sim.run(last_start, Path_(dict(env)), set()):
            if end == END_LABEL:
                reached_endings.add(path.last)
    for ending in project.bible.endings:
        if ending not in reached_endings:
            sim.problems.append(f"el final '{ending}' no se alcanza en las rutas simuladas")

    # 2) Rutas dentro de cada capítulo para cada entrada.
    plans = []
    for idx, ch in enumerate(project.chapters):
        start = chapter_starts[idx]
        exits = {chapter_starts[idx + 1]} if idx + 1 < len(chapter_starts) else {END_LABEL}
        plan = ChapterPlan(ch.chapter, start, exits, entries[start] or [dict(defaults)], [])
        if not entries[start]:
            sim.problems.append(f"el capítulo {ch.chapter} no se alcanza jugando desde el inicio")
        seen = set()
        for e_idx, env in enumerate(plan.entries):
            count = 0
            for path, end in sim.run(start, Path_(dict(env)), exits):
                key = (e_idx, tuple(path.choices), end)
                if key in seen:
                    continue
                seen.add(key)
                plan.routes.append((e_idx, path.choices, end))
                count += 1
                if count >= MAX_PATHS_PER_ENTRY:
                    sim.problems.append(f"capítulo {ch.chapter}: más de {MAX_PATHS_PER_ENTRY} rutas, se prueban solo las primeras")
                    break
        plans.append(plan)
    return plans, sim.problems


def suite_name(chapter: int) -> str:
    return f"factory_capitulo_{chapter}"


def gen_tests(project: Project) -> tuple[str, list[str]]:
    plans, problems = plan_tests(project)
    out = [HEADER, "# Labels de entrada: preparan las variables y saltan al inicio de cada capítulo.\n"]
    for plan in plans:
        for e_idx, env in enumerate(plan.entries):
            out.append(f"label factory_test_ch{plan.chapter}_e{e_idx}:")
            for n, v in sorted(env.items()):
                out.append(f"{IND}$ {n} = {v!r}")
            out.append(f"{IND}jump {plan.entry_label}\n")
    for plan in plans:
        out.append(f"testsuite {suite_name(plan.chapter)}:")
        if not plan.routes:
            out.append(f"{IND}testcase sin_rutas:\n{IND * 2}pass\n")
            continue
        for r_idx, (e_idx, choices, end) in enumerate(plan.routes, 1):
            out.append(f"{IND}testcase ruta_{r_idx}:")
            out.append(f"{IND * 2}# opciones: {' > '.join(choices) or '(ninguna)'}")
            out.append(f'{IND * 2}run Start("factory_test_ch{plan.chapter}_e{e_idx}")')
            for c in choices:
                out.append(f'{IND * 2}advance until screen "choice"')
                out.append(f"{IND * 2}click {rstr(c)}")
            out.append(f"{IND * 2}advance until label {end}")  # sin comillas: Ren'Py 8.5 solo acepta el nombre
        out.append("")
    return "\n".join(out) + "\n", problems
