import json
import shutil
from pathlib import Path

import pytest

from factory.assemble import assemble_chapter, save_scene
from factory.checks import check_project, missing_art
from factory.context import (ContextBuilder, ContextOverflow, Fact, MemoryUpdate, ModelWindow, Section,
                             StoryMemory, TaskCard, Thread, apply_update, coder_scene_sections)
from factory.pipeline import Pipeline, Step, expand_chapters, initial_plan
from factory.project import load_project
from factory.schemas import Outline, Scene
from factory.testgen import plan_tests

DEMO = Path(__file__).parent.parent / "examples" / "demo"


@pytest.fixture
def demo(tmp_path):
    dst = tmp_path / "demo"
    shutil.copytree(DEMO, dst, ignore=shutil.ignore_patterns("game", "reports", "state"))
    return dst


OUTLINE = Outline.model_validate({"chapters": [
    {"number": 1, "title": "Niebla", "summary": "Lía vuelve.", "scenes": [
        {"label": "ch1_muelle", "summary": "Lía llega al muelle y Mira la recibe enfadada."},
        {"label": "ch1_faro", "summary": "Lía entra al faro."}]},
    {"number": 2, "title": "La puerta", "summary": "La puerta.", "scenes": [
        {"label": "ch2_sotano", "summary": "Lía y Mira bajan al sótano."}]}]})


# ---------------------------------------------------------------- constructor de contexto

def test_builder_shortens_then_drops_low_priority():
    b = ContextBuilder(ModelWindow(num_ctx=600, reserve_output=100, safety=0.0))
    secs = [Section("Tarea", "haz la escena", 0),
            Section("Biblia", "x" * 3000, 4, short="biblia corta"),
            Section("Hilos", "y" * 3000, 3)]
    out = b.build(secs)
    assert "Biblia" in out.shortened
    assert "Hilos" in out.dropped
    assert "Tarea" in out.included and out.tokens <= out.budget


def test_builder_raises_when_mandatory_does_not_fit():
    b = ContextBuilder(ModelWindow(num_ctx=200, reserve_output=100, safety=0.0))
    with pytest.raises(ContextOverflow):
        b.build([Section("Tarea", "z" * 5000, 0)])


def test_coder_context_fits_and_keeps_essentials(demo):
    p = load_project(demo)
    mem = StoryMemory(facts=[Fact(id="f1", text="El padre de Lía desapareció en el faro.", chapter=1,
                                  tags=["lia"], importance=3)],
                      threads=[Thread(id="t1", text="¿Qué hay tras la puerta?", opened_in=1)])
    card = TaskCard(role="Coder", goal="Escribe la escena", output_schema=Scene.model_json_schema(),
                    acceptance=["usa solo ids del reparto"])
    secs = coder_scene_sections(p, mem, OUTLINE.chapters[0], "ch1_muelle", card, "", [])
    out = ContextBuilder(ModelWindow(num_ctx=8192, reserve_output=2048)).build(secs)
    assert "El padre de Lía desapareció" in out.prompt
    assert "mira (Mira)" in out.prompt           # personaje nombrado en el resumen de la escena
    assert '"bloqueado"' in out.prompt           # salida de emergencia en vez de inventar


def test_memory_update_merges(demo):
    mem = StoryMemory(threads=[Thread(id="t1", text="¿Qué hay tras la puerta?", opened_in=1)])
    upd = MemoryUpdate(chapter=2, synopsis="Abren la puerta.", summary="...", resolved_threads=["t1", "t9"],
                       new_facts=[Fact(id="f2", text="La llave estaba en el faro.", chapter=2, tags=["lia"])])
    warnings = apply_update(mem, upd, ["a", "b"])
    assert mem.threads[0].resolved_in == 2
    assert any("t9" in w for w in warnings)
    assert mem.chapters[2].last_lines == ["a", "b"]
    path = demo / "state" / "memory.json"
    mem.save(path)
    assert StoryMemory.load(path).chapters[2].synopsis == "Abren la puerta."


# ---------------------------------------------------------------- pipeline

def test_pipeline_next_step_and_gates():
    p = initial_plan()
    s = p.next_step()
    assert s.id == "scout"
    p.start(s); p.complete(s)
    gate = p.next_step()
    p.start(gate)
    assert gate.status == "waiting_human"
    assert p.next_step() is None                     # nada más puede avanzar sin ti
    p.answer("gate_idea", "la quiero más oscura")
    assert p.next_step().id == "biblia"


def test_pipeline_auto_gate():
    p = initial_plan()
    p.auto_gates = ["gate_idea"]
    for _ in range(2):
        s = p.next_step(); p.start(s)
        if s.status == "running":
            p.complete(s)
    assert p.get("gate_idea").status == "done"


def test_failure_policy_retry_split_escalate():
    p = Pipeline(steps=[Step(id="arte", role="Artista", kind="art", gpu="image", splittable=True)])
    s = p.get("arte")
    assert p.on_failure(s, ["e1"]).action == "retry"
    assert p.on_failure(s, ["e2"]).action == "retry"
    assert p.on_failure(s, ["e3"]).action == "split"
    s.split_into = ["x"]
    d = p.on_failure(s, ["e4"])
    assert d.action == "escalate" and s.status == "waiting_human"


def test_blocked_asks_director_then_human():
    p = Pipeline(steps=[Step(id="esc", role="Coder", kind="llm", gpu="llm")])
    s = p.get("esc")
    assert p.on_blocked(s, "no sé quién es el padre", ["nombre del padre"]).action == "ask_director"
    assert p.on_blocked(s, "sigo sin saberlo", []).action == "escalate"
    assert p.report()["esperando_tu_respuesta"][0]["paso"] == "esc"


def test_expand_and_split_rewire_dependencies():
    p = initial_plan()
    expand_chapters(p, OUTLINE)
    assert p.get("cap2_escena_ch2_sotano").depends_on == ["cap1_cronista"]
    arte = p.get("arte")
    p.split(arte, [Step(id="arte_personajes", role="Artista", kind="art", gpu="image", depends_on=["gate_aspecto"]),
                   Step(id="arte_fondos", role="Artista", kind="art", gpu="image", depends_on=["arte_personajes"])])
    assert "arte_fondos" in p.get("cap1_tester").depends_on


def test_prefers_loaded_gpu():
    p = Pipeline(steps=[Step(id="img", role="Artista", kind="art", gpu="image"),
                        Step(id="txt", role="Coder", kind="llm", gpu="llm")], loaded_gpu="llm")
    assert p.next_step().id == "txt"


def test_pipeline_save_load(tmp_path):
    p = initial_plan()
    p.save(tmp_path / "pipeline.json")
    assert Pipeline.load(tmp_path / "pipeline.json").steps[0].id == "scout"


# ---------------------------------------------------------------- montaje y huecos parcheados

def test_assemble_chapter_from_scenes(demo):
    ch1 = json.loads((demo / "plan/chapters/chapter_1.json").read_text(encoding="utf-8"))
    for sc in ch1["scenes"][:1]:
        save_scene(demo, 1, Scene.model_validate(sc))
    ch, missing = assemble_chapter(demo, OUTLINE.chapters[0])
    assert ch is None and missing == ["ch1_faro"]


def test_new_checks_and_art_requests(demo):
    path = demo / "plan/chapters/chapter_1.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    d["scenes"][0]["beats"] += [{"show": "mira", "expr": "llorando"}, {"say": "narrator", "text": "a" * 400},
                                {"menu": [{"text": "Única opción"}]}]
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    p = load_project(demo)
    msgs = " | ".join(i.msg for i in check_project(p))
    assert "pártela" in msgs and "una sola opción" in msgs
    reqs = missing_art(p)
    assert reqs[0]["tipo"] == "expresion" and reqs[0]["id"] == "llorando"


def test_unknown_ending_and_budget(demo):
    b = json.loads((demo / "plan/bible.json").read_text(encoding="utf-8"))
    b["endings"].append("ch2_inexistente")
    (demo / "plan/bible.json").write_text(json.dumps(b), encoding="utf-8")
    (demo / "proyecto.toml").write_text("[limites]\nmax_imagenes = 3\n", encoding="utf-8")
    msgs = " | ".join(i.msg for i in check_project(load_project(demo)) if i.level == "error")
    assert "ch2_inexistente" in msgs and "presupuesto es 3" in msgs


def test_unreachable_ending_is_reported(demo):
    path = demo / "plan/chapters/chapter_2.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    d["scenes"][0]["beats"][-1] = {"jump": "ch2_juntas"}   # ch2_sola solo queda por el fallo del minijuego
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    _, problems = plan_tests(load_project(demo))
    assert any("ch2_sola" in pr for pr in problems)
