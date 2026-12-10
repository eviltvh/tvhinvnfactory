"""Estilo de pies por personaje: esquema, ayuda al Director de Imagen y preferencia en el juego."""
import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from factory.agentes import pies_ayuda
from factory.checks import check_project
from factory.compiler import PIES_MARK, compile_project, patch_preferences
from factory.project import load_project
from factory.schemas import CharacterSpec

DEMO = Path(__file__).resolve().parent.parent / "examples" / "demo"
# Fragmento real de screens.rpy de la plantilla de Ren'Py (screen preferences).
SCREENS = '''screen preferences():

    tag menu

    use game_menu(_("Preferences"), scroll="viewport"):

        vbox:

            hbox:
                box_wrap True

                vbox:
                    style_prefix "check"
                    label _("Skip")
                    textbutton _("Unseen Text") action Preference("skip", "toggle")

                ## Additional vboxes of type "radio_pref" or "check_pref" can be added here, to
                ## add additional creator-defined preferences.

            null height (4 * gui.pref_spacing)

screen history():
    tag menu
'''


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.delenv("RENPY_SDK", raising=False)
    monkeypatch.delenv("RENPY_TEMPLATE", raising=False)
    monkeypatch.setattr("factory.project.repo_env", lambda: {})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root = tmp_path / "demo"
    shutil.copytree(DEMO, root, ignore=shutil.ignore_patterns("game", "reports", "state"))
    return root


def test_esquema_pies():
    assert CharacterSpec(id="a", name="A").pies == "humanoide"
    with pytest.raises(ValidationError):
        CharacterSpec(id="a", name="A", pies="pezuñas")


def test_demo_pies_y_check(demo):
    p = load_project(demo)
    assert {c.id: c.pies for c in p.art.characters} == {"lia": "animal", "mira": "humanoide"}
    assert not [i for i in check_project(p) if i.level == "error"]


def test_ayuda_tags():
    assert "five toes" in pies_ayuda("humanoide") and "anthro feet" in pies_ayuda("humanoide")
    assert "paw pads" in pies_ayuda("animal", "cat") and "cat paws" in pies_ayuda("animal", "cat")
    assert "<especie>" in pies_ayuda("animal")


def test_compila_variantes_y_selector(demo):
    (demo / "game").mkdir()
    (demo / "game" / "screens.rpy").write_text(SCREENS)
    compile_project(load_project(demo))
    pies = (demo / "game" / "factory_gen" / "pies.rpy").read_text()
    assert "define factory_pies_personaje = {'lia': 'animal', 'mira': 'humanoide'}" in pies
    assert 'image pies_lia = ConditionSwitch("factory_pies_de(\'lia\') == \'animal\'"' in pies
    assert 'SetField(persistent, "factory_pies", "animal")' in pies
    assert (demo / "game" / "factory_gen" / "pies_animal.png").exists()
    images = (demo / "game" / "factory_gen" / "images.rpy").read_text()
    assert 'Transform("pies_mira", xalign=0.5, yalign=1.0)' in images
    screens = (demo / "game" / "screens.rpy").read_text()
    assert screens.count(PIES_MARK) == 1
    # el use queda dentro de screen preferences, tras el comentario y con su sangría
    pref = screens.split("screen history")[0]
    assert "                use factory_pies_pref" in pref.split("creator-defined preferences.")[1]
    compile_project(load_project(demo))                       # recompilar no lo duplica
    assert (demo / "game" / "screens.rpy").read_text().count(PIES_MARK) == 1


def test_cambiar_art_spec_sigue_coherente(demo):
    spec = json.loads((demo / "plan" / "art_spec.json").read_text())
    spec["characters"][0]["pies"] = "humanoide"
    (demo / "plan" / "art_spec.json").write_text(json.dumps(spec))
    compile_project(load_project(demo))
    pies = (demo / "game" / "factory_gen" / "pies.rpy").read_text()
    assert "{'lia': 'humanoide', 'mira': 'humanoide'}" in pies


def test_sin_gancho_avisa(tmp_path):
    (tmp_path / "screens.rpy").write_text("screen preferences():\n    tag menu\n")
    assert "a mano" in patch_preferences(tmp_path)
