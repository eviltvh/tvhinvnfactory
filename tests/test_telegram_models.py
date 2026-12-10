import json
import shutil
from pathlib import Path

import pytest

from factory.control import apply_inbox, is_paused, send_command, take_commands
from factory.models import builder_for, load_models
from factory.pipeline import expand_chapters, initial_plan
from factory.schemas import Outline
from factory.telegram_bot import FactoryBot

DEMO = Path(__file__).parent.parent / "examples" / "demo"
OWNER = 111
STRANGER = 999


class FakeApi:
    def __init__(self):
        self.calls = []

    def call(self, method, data, files=None):
        self.calls.append((method, data, files))
        return {}

    def texts(self):
        return [d["text"] for m, d, _ in self.calls if m == "sendMessage"]


@pytest.fixture
def demo(tmp_path):
    dst = tmp_path / "demo"
    shutil.copytree(DEMO, dst, ignore=shutil.ignore_patterns("game", "reports", "state"))
    return dst


def msg(chat, text):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "text": text}}


def pipeline_waiting_on_idea(root):
    p = initial_plan()
    s = p.next_step(); p.start(s); p.complete(s)
    p.start(p.next_step())                    # gate_idea queda esperando
    p.save(root / "state" / "pipeline.json")
    return p


# ---------------------------------------------------------------- modelos

def test_models_defaults_and_switch(demo):
    m = load_models(demo)
    assert m.llm_for("Coder")[0] == "gptoss"
    m.use("coder", "qwen3")
    assert load_models(demo).llm_for("Coder")[0] == "qwen3"      # persiste
    assert builder_for(load_models(demo), "Coder").window.num_ctx == 16384
    m.use("todos", "ligero")
    assert all(load_models(demo).llm_for(r)[0] == "ligero" for r in ("scout", "cronista"))
    m.use("imagen", "illustrious")
    assert load_models(demo).image_for("fondos")[0] == "illustrious"
    load_models(demo).reset()
    assert load_models(demo).llm_for("Coder")[0] == "gptoss"


def test_models_reject_unknown(demo):
    m = load_models(demo)
    with pytest.raises(ValueError):
        m.use("coder", "noexiste")
    with pytest.raises(ValueError):
        m.use("panadero", "qwen3")
    with pytest.raises(ValueError):
        m.use_profile("noexiste")


def test_profile(demo):
    load_models(demo).use_profile("rapido")
    assert load_models(demo).llm_for("Director General")[0] == "qwen3"


def test_project_modelos_toml_overrides_repo(demo):
    (demo / "modelos.toml").write_text(
        '[llm.solo]\nnombre = "x:1b"\n[roles]\ncoder = "solo"\n', encoding="utf-8")
    m = load_models(demo)
    assert m.llm_for("coder")[1].nombre == "x:1b"
    with pytest.raises(KeyError):
        m.llm_for("scout")


# ---------------------------------------------------------------- buzón

def test_inbox_applies_approval_and_changes(demo):
    p = pipeline_waiting_on_idea(demo)
    send_command(demo, "cambios", "gate_idea", "más oscura")
    log = apply_inbox(demo, p)
    assert "se rehacen scout" in log[0]
    assert p.get("scout").status == "pending"
    assert "más oscura" in p.get("scout").errors[-1]
    assert take_commands(demo) == []
    send_command(demo, "aprobar", "gate_idea")
    apply_inbox(demo, p)
    assert p.get("gate_idea").status == "done"
    assert (demo / "state" / "feedback.jsonl").exists()


def test_chapter_changes_redo_coder_steps(demo):
    p = initial_plan()
    expand_chapters(p, Outline.model_validate({"chapters": [{"number": 1, "title": "t", "summary": "s", "scenes": [
        {"label": "ch1_a", "summary": "a"}, {"label": "ch1_b", "summary": "b"}]}]}))
    for s in p.steps:
        s.status = "done"
    p.get("cap1_gate").status = "waiting_human"
    redo = p.request_changes("cap1_gate", "Mira debe dudar más")
    assert set(redo) == {"cap1_escena_ch1_a", "cap1_escena_ch1_b", "cap1_montaje", "cap1_tester"}
    assert "Mira debe dudar" in p.get("cap1_escena_ch1_b").errors[-1]
    assert p.get("cap1_cronista").status == "done"


def test_pause_flag(demo):
    send_command(demo, "pausa")
    assert is_paused(demo)
    send_command(demo, "reanudar")
    assert not is_paused(demo)


# ---------------------------------------------------------------- bot

def test_stranger_is_ignored_but_told_its_id(demo):
    api = FakeApi()
    bot = FactoryBot(demo, api, [OWNER])
    bot.handle_update(msg(STRANGER, "/pausa"))
    assert "999" in api.texts()[0]
    assert not is_paused(demo)


def test_status_and_pending_notification_once(demo):
    pipeline_waiting_on_idea(demo)
    (demo / "plan" / "propuestas.json").write_text('{"propuestas": ["faro", "tren"]}', encoding="utf-8")
    api = FakeApi()
    bot = FactoryBot(demo, api, [OWNER])
    bot.handle_update(msg(OWNER, "/estado"))
    assert "Progreso: 1/" in api.texts()[0]
    assert bot.notify_pending() == 1
    method, data, _ = api.calls[-1]
    assert "faro" in data["text"]
    assert data["reply_markup"]["inline_keyboard"][0][0]["callback_data"] == "ok:gate_idea"
    assert bot.notify_pending() == 0                       # no repite el aviso


def test_buttons_approve_and_request_changes(demo):
    pipeline_waiting_on_idea(demo)
    api = FakeApi()
    bot = FactoryBot(demo, api, [OWNER])
    cb = lambda data: {"update_id": 2, "callback_query": {"id": "q", "data": data,  # noqa: E731
                                                          "message": {"chat": {"id": OWNER}}}}
    bot.handle_update(cb("cambios:gate_idea"))
    bot.handle_update(msg(OWNER, "que pase en Japón"))
    cmds = take_commands(demo)
    assert cmds[0]["cmd"] == "cambios" and cmds[0]["text"] == "que pase en Japón"
    bot.handle_update(cb("ok:gate_idea"))
    assert take_commands(demo)[0]["cmd"] == "aprobar"


def test_model_commands_from_telegram(demo):
    api = FakeApi()
    bot = FactoryBot(demo, api, [OWNER])
    bot.handle_update(msg(OWNER, "/usar coder qwen3"))
    assert "coder -> qwen3" in api.texts()[-1]
    bot.handle_update(msg(OWNER, "/modelos"))
    assert "coder: qwen3" in api.texts()[-1]
    bot.handle_update(msg(OWNER, "/usar coder"))
    assert api.texts()[-1].startswith("Error")


def test_gallery_sends_photos(demo):
    img = demo / "game" / "images" / "mira.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"\x89PNG fake")
    (demo / "assets").mkdir()
    (demo / "assets" / "manifest.json").write_text(json.dumps({"assets": [
        {"image": "mira casual feliz", "file": "images/mira.png"}]}), encoding="utf-8")
    api = FakeApi()
    bot = FactoryBot(demo, api, [OWNER])
    bot.handle_update(msg(OWNER, "/galeria mira"))
    assert api.calls[-1][0] == "sendPhoto" and api.calls[-1][2]["photo"] == img
    bot.handle_update(msg(OWNER, "/galeria lia"))
    assert "Todavía no hay" in api.texts()[-1]
