"""Panel web: estado legible, respuestas por el buzón y el servidor HTTP."""
import json
import threading
import urllib.request

import pytest

from factory import panel
from factory.agentes import Agentes
from factory.control import take_commands
from factory.models import load_models
from factory.orquestador import Fabrica, nueva
from factory.pipeline import Pipeline

from test_orquestador import FakeBackend, aislado, fake_llm  # noqa: F401 (fixture autouse)


def hasta_idea(tmp_path, modo="semi_esperar"):
    root = tmp_path / "projects" / "beta"
    nueva(root, idea="faro", capitulos=2)
    models = load_models(root)
    fab = Fabrica(root, models=models, agentes=Agentes(root, models, fake_llm()), backend=FakeBackend(),
                  modo=modo, out=lambda _: None, espera=0)
    fab._cambiar_gpu = lambda gpu: None
    fab.correr(max_pasos=2)            # scout + gate_idea (queda esperando)
    return root, fab


def test_estado_y_carta_de_ideas(tmp_path):
    root, _ = hasta_idea(tmp_path)
    e = panel.estado(root)
    assert e["situacion"] == "te_espera" and not e["corriendo"]
    assert e["carta"]["tipo"] == "idea" and [i["title"] for i in e["carta"]["ideas"]] == ["Idea 1", "Idea 2", "Idea 3"]
    assert e["etapas"][0]["nombre"] == "Idea" and e["etapas"][0]["estado"] == "te espera"


def test_semi_esperar_sigue_solo_tras_elegir(tmp_path):
    root, fab = hasta_idea(tmp_path)
    panel.responder(root, "gate_idea", "aprobar", "2, más oscuro")
    assert fab.correr() == 0              # el resto de puntos de aprobación se aprueban solos
    p = Pipeline.load(root / "state" / "pipeline.json")
    assert p.finished() and p.get("gate_idea").respuesta == "2, más oscuro"
    assert json.loads((root / "plan" / "theme.json").read_text())["title"] == "Idea 2"
    e = panel.estado(root)
    assert e["situacion"] == "terminada" and e["jugable"]


def test_manual_muestra_estructura_y_personajes(tmp_path):
    root, fab = hasta_idea(tmp_path, modo="esperar")
    panel.responder(root, "gate_idea", "aprobar", "1")
    fab.correr(max_pasos=3)
    c = panel.estado(root)["carta"]
    assert c["tipo"] == "estructura" and c["titulo_novela"] == "El faro" and len(c["capitulos"]) == 2
    panel.responder(root, "gate_estructura", "aprobar")
    for _ in range(30):                  # paso a paso hasta que pida revisar a los personajes
        fab.correr(max_pasos=1)
        if panel.estado(root)["carta"]:
            break
    c = panel.estado(root)["carta"]
    assert c["tipo"] == "aspecto"
    assert {x["id"] for x in c["personajes"]} == {"lia", "mira"} and all(x["imagen"] for x in c["personajes"])


def test_responder_cambios_y_saltar(tmp_path):
    root, _ = hasta_idea(tmp_path)
    with pytest.raises(ValueError):
        panel.responder(root, "gate_idea", "cambios", "")
    panel.responder(root, "gate_idea", "cambios", "más humor")
    panel.responder(root, "scout", "saltar")
    cmds = take_commands(root)
    assert [(c["cmd"], c["text"]) for c in cmds] == [("cambios", "más humor"), ("responder", "saltar")]
    with pytest.raises(StopIteration):
        panel.responder(root, "no_existe", "aprobar")


def test_nombres_legibles():
    assert panel.nombre_paso("cap2_gate") == "Tú revisas el capítulo 2"
    assert panel.nombre_paso("cap1_escena_ch1_a") == "Escribir la escena «ch1_a»"
    assert panel.etapa("cap3_tester") == "Capítulo 3" and panel.etapa("build_final") == "Final"
    assert panel._slug("Una bruja ÁRBOL en el café") == "una_bruja_arbol_en"


def test_servidor_http(tmp_path, monkeypatch):
    root, _ = hasta_idea(tmp_path)
    srv = panel.servidor(0, tmp_path / "projects")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"F\xc3\xa1brica de novelas" in urllib.request.urlopen(base + "/").read()
        lista = json.loads(urllib.request.urlopen(base + "/api/novelas").read())
        assert lista["novelas"][0]["nombre"] == "beta"

        def post(path, datos, cabeceras=None):
            req = urllib.request.Request(base + path, json.dumps(datos).encode(), method="POST",
                                         headers=cabeceras if cabeceras is not None else {"X-Panel": "1"})
            return urllib.request.urlopen(req)
        # sin la cabecera del panel (p. ej. otra web) no se aceptan órdenes
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/novela/beta/pausa", {"pausar": True}, {})
        assert e.value.code == 403
        # nada fuera de game/ y assets/
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/archivo/beta/state/pipeline.json")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/archivo/beta/../../etc/passwd")
        arrancadas = []
        monkeypatch.setattr(panel, "arrancar", lambda r, m: arrancadas.append(m) or 1)
        # si la fábrica está parada, contestar la vuelve a arrancar
        post("/api/novela/beta/responder", {"paso": "gate_idea", "accion": "aprobar", "texto": "3"})
        assert take_commands(root)[0]["text"] == "3" and arrancadas == ["semi"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_detecta_codigo_viejo(monkeypatch):
    import os
    pid = os.getpid()
    t = panel.inicio_proceso(pid)
    assert t and abs(t - __import__("time").time()) < 3600
    monkeypatch.setattr(panel, "_codigo_mtime", lambda: t + 100)
    assert panel.codigo_viejo(pid) and not panel.codigo_viejo(None)
    monkeypatch.setattr(panel, "_codigo_mtime", lambda: t - 100)
    assert not panel.codigo_viejo(pid)


def test_rescata_datos_pegados_tras_el_esquema():
    """Respuesta real de gpt-oss: el esquema, una llave de más, y luego los datos."""
    from factory.agentes import ArteOut, extract_json, desenvolver, rescatar_claves
    sch = ArteOut.model_json_schema()
    datos = {"personajes": [{"id": "lucia", "color": "#ffb6c1", "base_tags": "furry, cat", "traje": "casual",
                             "traje_tags": "simple", "expresiones": [{"id": "neutral", "tags": "calm"},
                                                                    {"id": "feliz", "tags": "smile"}]}],
             "lugares": [{"id": "salon", "tags": "indoors"}],
             "cgs": [{"id": "arco", "personajes": ["lucia"], "tags": "close-up"}]}
    texto = json.dumps(sch)[:-1] + "}," + json.dumps(datos)[1:]
    with pytest.raises(Exception):
        desenvolver(extract_json(texto), sch)
    assert ArteOut.model_validate(rescatar_claves(texto, sch)).personajes[0].id == "lucia"
