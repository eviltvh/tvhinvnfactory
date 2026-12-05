import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from factory.checks import check_project
from factory.compiler import compile_project, merge_keep_blocks
from factory.project import load_project
from factory.schemas import Beat
from factory.testgen import plan_tests

DEMO = Path(__file__).parent.parent / "examples" / "demo"


@pytest.fixture
def demo(tmp_path):
    dst = tmp_path / "demo"
    shutil.copytree(DEMO, dst, ignore=shutil.ignore_patterns("game", "reports"))
    return dst


def _edit_chapter(root, n, fn):
    path = root / "plan" / "chapters" / f"chapter_{n}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_demo_has_no_errors(demo):
    issues = check_project(load_project(demo))
    assert not [i for i in issues if i.level == "error"]


def test_compile_writes_expected_files(demo):
    p = load_project(demo)
    compile_project(p)
    gen = demo / "game" / "factory_gen"
    ch1 = (gen / "chapter_1.rpy").read_text(encoding="utf-8")
    assert "show mira casual enfadada at right with dissolve" in ch1
    assert '"Disculparse":' in ch1 and "$ afinidad_mira += 1" in ch1
    assert "[[no tocar]" in ch1                      # interpolación escapada
    assert "jump ch2_sotano" in ch1                  # enlace al siguiente capítulo
    ch2 = (gen / "chapter_2.rpy").read_text(encoding="utf-8")
    assert "call minijuego_cerradura(dificultad=2)" in ch2
    assert "if not _return:\n        jump ch2_fallo" in ch2
    assert (demo / "game" / "custom" / "minijuego_cerradura.rpy").exists()


def test_keep_blocks_survive_regeneration(demo):
    p = load_project(demo)
    compile_project(p)
    f = demo / "game" / "factory_gen" / "chapter_1.rpy"
    text = f.read_text(encoding="utf-8").replace(
        "label ch1_faro:\n",
        "label ch1_faro:\n    # factory: keep efecto\n    with vpunch\n    # factory: end efecto\n")
    f.write_text(text, encoding="utf-8")
    compile_project(load_project(demo))
    regenerated = f.read_text(encoding="utf-8")
    assert "label ch1_faro:\n    # factory: keep efecto\n    with vpunch" in regenerated


def test_keep_file_is_never_overwritten(demo):
    p = load_project(demo)
    compile_project(p)
    f = demo / "game" / "factory_gen" / "chapter_2.rpy"
    f.write_text("# factory: keep-file\nlabel ch2_sotano:\n    return\n", encoding="utf-8")
    res = compile_project(load_project(demo))
    assert f in res.skipped
    assert f.read_text(encoding="utf-8").startswith("# factory: keep-file")


def test_orphan_keep_blocks_reported():
    old = "label viejo:\n    # factory: keep x\n    pass\n    # factory: end x\n"
    new, orphans = merge_keep_blocks("label nuevo:\n    pass\n", old)
    assert orphans == ["x"]


def test_checks_catch_broken_references(demo):
    def breakit(d):
        beats = d["scenes"][0]["beats"]
        beats.append({"show": "nadie"})
        beats.append({"show": "mira", "expr": "bailando"})
        beats.append({"jump": "no_existe"})
        beats.append({"add": {"dinero": 1}})
        beats.append({"call": "minijuego_cerradura", "args": {"dificultad": "alta"}})
    _edit_chapter(demo, 1, breakit)
    msgs = " | ".join(i.msg for i in check_project(load_project(demo)) if i.level == "error")
    assert "personaje 'nadie'" in msgs
    assert "expresión 'bailando'" in msgs
    assert "label inexistente 'no_existe'" in msgs
    assert "variable 'dinero'" in msgs
    assert "'dificultad' debe ser int" in msgs


def test_beat_needs_exactly_one_kind():
    with pytest.raises(ValidationError):
        Beat.model_validate({"say": "mira", "show": "mira", "text": "hola"})
    with pytest.raises(ValidationError):
        Beat.model_validate({"say": "mira"})


def test_routes_cover_every_choice_and_branch(demo):
    plans, problems = plan_tests(load_project(demo))
    ch1, ch2 = plans
    assert sorted(r[1] for r in ch1.routes) == [["Disculparse"], ["Ignorarla"]]
    # El capítulo 2 se alcanza con afinidad 1 y con afinidad 0: una ruta por cada rama del if.
    assert {e["afinidad_mira"] for e in ch2.entries} == {0, 1}
    assert len(ch2.routes) == 2
    assert not problems


def test_infinite_loop_is_reported(demo):
    _edit_chapter(demo, 1, lambda d: d["scenes"][2]["beats"].append({"jump": "ch1_muelle"}))
    _, problems = plan_tests(load_project(demo))
    assert any("bucle" in p for p in problems)
