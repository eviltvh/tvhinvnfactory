"""La fábrica de punta a punta con un LLM y un ComfyUI simulados (sin GPU)."""
import json
import re
from pathlib import Path

import pytest

from factory.agentes import Agentes, extract_json, AgentError
from factory.artistas import build_graph, cut_out, ImageJob
from factory.models import load_models
from factory.orquestador import Fabrica, escribir_resumen, nueva
from factory.pipeline import Pipeline

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402


def fake_llm(fallos: dict | None = None):
    fallos = dict(fallos or {})

    def call(role, prompt, schema, meta):
        meta.update({"modelo": "falso", "tokens_prompt": len(prompt) // 4, "segundos": 0.1})
        if fallos.get(role):
            fallos[role] -= 1
            return "esto no es json"
        if role == "Scout":
            t = {"genre": "misterio", "tone": "melancólico", "premise": "Una chica vuelve al faro."}
            return json.dumps({"propuestas": [dict(t, title=f"Idea {i}") for i in (1, 2, 3)]})
        if role == "Director General":
            return json.dumps({"title": "El faro", "premise": "p", "world": "w",
                               "personajes": [{"id": "lia", "nombre": "Lía", "rol": "prota", "descripcion": "d"},
                                              {"id": "mira", "nombre": "Mira", "rol": "amiga", "descripcion": "d"}],
                               "variables": [{"nombre": "afinidad_mira", "inicial": 0}],
                               "finales": ["juntas", "sola"]})
        if role == "Director de Historia":
            caps = [{"number": n, "title": f"Cap {n}", "summary": "s",
                     "scenes": [{"label": f"ch{n}_a", "summary": "Lía y Mira en el muelle [DECISIÓN]"},
                                {"label": f"ch{n}_b", "summary": "Mira se enfada"},
                                {"label": f"ch{n}_c", "summary": "Lía en el faro"}]} for n in (1, 2)]
            return json.dumps({"chapters": caps})
        if role == "Director de Imagen":
            ex = [{"id": "neutral", "tags": "closed mouth"}, {"id": "feliz", "tags": "smile"},
                  {"id": "triste", "tags": "sad"}]
            return json.dumps({"personajes": [
                {"id": "lia", "color": "#9ec5ff", "base_tags": "1girl, black hair", "traje": "casual",
                 "traje_tags": "raincoat", "expresiones": ex},
                {"id": "mira", "color": "#ff9e9e", "base_tags": "1girl, silver hair", "traje": "casual",
                 "traje_tags": "scarf", "expresiones": ex}],
                "lugares": [{"id": "muelle", "tags": "pier"}, {"id": "faro", "tags": "lighthouse"}],
                "cgs": [{"id": "abrazo", "personajes": ["lia", "mira"], "tags": "hug"}]})
        if role == "Coder":
            label = re.search(r"label: (ch\d+_\w+)", prompt).group(1)
            beats = [{"scene": "muelle", "transition": "fade"},
                     {"show": "mira", "expr": "feliz", "at": "right"},
                     {"say": "mira", "text": "Hola."},
                     {"say": "narrator", "text": "El viento sopla."}]
            if label.endswith("_a"):
                beats.append({"menu": [{"text": "Sonreír", "add": {"afinidad_mira": 1}}, {"text": "Callar"}]})
            if label == "ch2_c":
                beats += [{"cg": "abrazo"}, {"say": "lia", "expr": "triste", "text": "Adiós."}]
            return json.dumps({"label": label, "beats": beats})
        if role == "Cronista":
            n = int(re.search(r"capítulo (\d+)", prompt).group(1))
            return json.dumps({"chapter": n, "synopsis": "s", "summary": "r",
                               "new_facts": [{"id": f"f{n}", "text": "Mira vive en el faro", "chapter": n,
                                              "tags": ["mira"], "importance": 2}]})
        raise AssertionError(role)
    return call


class FakeBackend:
    def __init__(self):
        self.jobs = []

    def generate(self, job, dest: Path):
        self.jobs.append(job)
        dest.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (job.width // 8, job.height // 8), "white")
        for x in range(30, 60):
            for y in range(30, img.height):
                img.putpixel((x, y), (200, 50, 50))
        img.save(dest)
        return {"segundos": 0.0}


@pytest.fixture(autouse=True)
def aislado(monkeypatch, tmp_path):
    """Los tests no tocan tu PC: ni el SDK de Ren'Py de .env, ni plantilla, ni proxies."""
    monkeypatch.setattr("factory.project.repo_env", lambda: {})
    monkeypatch.setattr("factory.orquestador.repo_env", lambda: {})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))       # ~/ai/... no existe en los tests
    for k in ("RENPY_SDK", "RENPY_TEMPLATE", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("no_proxy", "*")


def make(tmp_path, llm=None, modo="auto"):
    root = tmp_path / "beta"
    nueva(root, idea="faro", capitulos=2)
    models = load_models(root)
    out = []
    fab = Fabrica(root, models=models, agentes=Agentes(root, models, llm or fake_llm()), backend=FakeBackend(),
                  modo=modo, out=out.append, espera=0)
    fab._cambiar_gpu = lambda gpu: None
    return root, fab, out


def test_de_punta_a_punta(tmp_path, monkeypatch):
    monkeypatch.delenv("RENPY_SDK", raising=False)
    root, fab, out = make(tmp_path)
    assert fab.correr() == 0, "\n".join(out)
    p = Pipeline.load(root / "state" / "pipeline.json")
    assert p.finished()
    assert (root / "game" / "factory_gen" / "chapter_2.rpy").exists()
    images = (root / "game" / "factory_gen" / "images.rpy").read_text()
    assert 'image mira casual feliz = Fixed("images/chars/mira/mira_casual_feliz.png", Transform("pies_mira"' in images
    assert 'image bg muelle = "images/bg/bg_muelle.png"' in images
    sprite = Image.open(root / "game" / "images/chars/lia/lia_casual_neutral.png")
    assert sprite.mode == "RGBA" and sprite.getpixel((0, 0))[3] == 0 and sprite.height == int(1080 * 0.92)
    assert Image.open(root / "game" / "images/bg/bg_muelle.png").size == (1920, 1080)
    # las expresiones salen de la referencia (img2img)
    assert any(j.init_image is not None and j.denoise < 1 for j in fab.backend.jobs)
    mem = json.loads((root / "state" / "memory.json").read_text())
    assert set(mem["chapters"]) == {"1", "2"}
    resumen = escribir_resumen(root).read_text()
    assert "| Coder |" in resumen
    assert (root / "custom" / "rpy" / "minijuego_cerradura.rpy").exists()   # showcase: Ren'Py propio


def test_reintenta_con_errores(tmp_path, monkeypatch):
    monkeypatch.delenv("RENPY_SDK", raising=False)
    root, fab, out = make(tmp_path, fake_llm({"Scout": 1}))
    fab.correr(max_pasos=2)
    lines = [json.loads(x) for x in (root / "state" / "metricas.jsonl").read_text().splitlines()]
    assert [x["ok"] for x in lines[:2]] == [False, True]
    assert "no contiene JSON" in " ".join(lines[0]["errores"])


def test_aprobaciones_en_terminal(tmp_path, monkeypatch):
    monkeypatch.delenv("RENPY_SDK", raising=False)
    respuestas = iter(["2, más oscuro", "q"])
    root, fab, out = make(tmp_path, modo="terminal")
    fab.inp = lambda _: next(respuestas)
    assert fab.correr() == 0
    p = Pipeline.load(root / "state" / "pipeline.json")
    assert p.get("gate_idea").status == "done" and p.get("gate_estructura").status == "waiting_human"
    assert json.loads((root / "plan" / "theme.json").read_text())["title"] == "Idea 2"
    assert json.loads((root / "plan" / "nota_idea.json").read_text())["nota"] == "más oscuro"
    assert "[2] Idea 2" in "\n".join(out)


def test_coder_rechaza_ids_inventados(tmp_path, monkeypatch):
    monkeypatch.delenv("RENPY_SDK", raising=False)
    base = fake_llm()
    malos = {"n": 1}

    def llm(role, prompt, schema, meta):
        if role == "Coder" and malos["n"]:
            malos["n"] -= 1
            label = re.search(r"label: (ch\d+_\w+)", prompt).group(1)
            return json.dumps({"label": label, "beats": [{"scene": "castillo"}, {"say": "pepe", "text": "x"}]})
        return base(role, prompt, schema, meta)
    root, fab, out = make(tmp_path, llm)
    assert fab.correr() == 0
    lines = [json.loads(x) for x in (root / "state" / "metricas.jsonl").read_text().splitlines()]
    bad = next(x for x in lines if x["rol"] == "Coder" and not x["ok"])
    assert any("castillo" in e for e in bad["errores"]) and any("pepe" in e for e in bad["errores"])


def test_extract_json_tolerante():
    assert extract_json('Claro:\n```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    with pytest.raises(AgentError):
        extract_json('{"a": 1')


def test_grafo_img2img():
    job = ImageJob("p", "n", 832, 1216, 28, 5.5, 1, "x.safetensors", init_image=Path("a.png"), denoise=0.5)
    g = build_graph(job, "subida.png")
    assert g["4"]["class_type"] == "VAEEncode" and g["8"]["inputs"]["image"] == "subida.png"
    assert g["5"]["inputs"]["denoise"] == 0.5


def test_nueva_no_pisa(tmp_path):
    nueva(tmp_path / "n")
    with pytest.raises(FileExistsError):
        nueva(tmp_path / "n")
    nueva(tmp_path / "n", force=True)


def test_escala_y_saltar(tmp_path, monkeypatch):
    monkeypatch.delenv("RENPY_SDK", raising=False)
    respuestas = iter(["saltar", "q"])
    root, fab, out = make(tmp_path, fake_llm({"Scout": 3}), modo="terminal")
    fab.inp = lambda _: next(respuestas)
    assert fab.correr() == 0
    p = Pipeline.load(root / "state" / "pipeline.json")
    assert p.get("scout").status == "done" and "saltado por el autor" in p.get("scout").errors
    assert "LA FÁBRICA NECESITA TU AYUDA en 'scout'" in "\n".join(out)


def test_comfy_backend_contra_servidor_falso(tmp_path):
    """Sube la imagen, manda el grafo, espera el historial y descarga el PNG."""
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from factory.artistas import ComfyBackend
    png = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(png, "PNG")
    seen = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/upload/image":
                seen["upload"] = b"filename=" in data
                self._json({"name": "subida.png"})
            elif self.path == "/prompt":
                seen["graph"] = json.loads(data)["prompt"]
                self._json({"prompt_id": "abc"})

        def do_GET(self):
            if self.path.startswith("/system_stats"):
                self._json({})
            elif self.path == "/history/abc":
                self._json({"abc": {"status": {"status_str": "success"},
                                    "outputs": {"7": {"images": [{"filename": "f.png", "subfolder": "", "type": "output"}]}}}})
            elif self.path.startswith("/view"):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(png.getvalue())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    models = load_models(tmp_path)
    models.cfg.comfyui_host = f"http://127.0.0.1:{srv.server_port}"
    init = tmp_path / "ref.png"
    init.write_bytes(png.getvalue())
    job = ImageJob("p", "n", 64, 64, 4, 5.0, 7, "Illustrious-XL-v2.0.safetensors", init_image=init, denoise=0.55)
    dest = tmp_path / "out.png"
    ComfyBackend(models, timeout=15).generate(job, dest)
    srv.shutdown()
    assert dest.read_bytes() == png.getvalue() and seen["upload"]
    assert seen["graph"]["8"]["inputs"]["image"] == "subida.png"


def test_auto_no_se_queda_esperando(tmp_path):
    root, fab, out = make(tmp_path, fake_llm({"Scout": 3}))
    assert fab.correr() == 0
    assert "Parado: 'scout' necesita tu ayuda" in "\n".join(out)


def test_semiautonomo_solo_pregunta_la_idea(tmp_path):
    preguntas = []
    root, fab, out = make(tmp_path, modo="semi")
    fab.inp = lambda texto: preguntas.append(texto) or "3, con humor"
    assert fab.correr() == 0
    assert len(preguntas) == 1 and "propuesta" in preguntas[0]
    p = Pipeline.load(root / "state" / "pipeline.json")
    assert p.finished() and p.get("gate_idea").respuesta == "3, con humor"
    assert json.loads((root / "plan" / "theme.json").read_text())["title"] == "Idea 3"
    assert "gate_estructura: aprobado automáticamente" in "\n".join(out)


def test_director_de_imagen_copia_el_esquema(tmp_path, monkeypatch):
    """gpt-oss (sin `format`) a veces devuelve el JSON Schema: error claro y reintento; si mete los
    datos dentro de "properties", se desenvuelven solos."""
    from factory.agentes import ArteOut, desenvolver
    monkeypatch.delenv("RENPY_SDK", raising=False)
    base = fake_llm()
    veces = {"n": 0}

    def llm(role, prompt, schema, meta):
        if role == "Director de Imagen":
            veces["n"] += 1
            assert "No copies el esquema" in prompt and '"base_tags": "1girl, adult woman' in prompt
            if veces["n"] == 1:
                meta.update({"modelo": "falso"})
                return json.dumps(ArteOut.model_json_schema())
            if veces["n"] == 2:
                datos = json.loads(base(role, prompt, schema, meta))
                return json.dumps({"type": "object", "title": "ArteOut", "properties": datos,
                                   "required": list(datos)})
        return base(role, prompt, schema, meta)
    root, fab, out = make(tmp_path, llm)
    assert fab.correr() == 0, "\n".join(out)
    lines = [json.loads(x) for x in (root / "state" / "metricas.jsonl").read_text().splitlines()]
    arte = [x for x in lines if x["rol"] == "Director de Imagen"]
    assert [x["ok"] for x in arte] == [False, True]
    assert "devolviste el ESQUEMA" in arte[0]["errores"][0]
    assert desenvolver({"a": 1}, ArteOut.model_json_schema()) == {"a": 1}


def test_desenvolver_variantes_del_esquema():
    from factory.agentes import ArteOut, desenvolver, inline_schema
    sch = ArteOut.model_json_schema()
    datos = {"personajes": [], "lugares": [{"id": "muelle", "tags": "pier"}], "cgs": []}
    # datos buenos + basura de esquema alrededor: se queda con los datos
    assert desenvolver({**datos, "$defs": {"X": {}}}, sch) == datos
    # datos dentro de "properties" sin "type" (lo que salió en el PC real)
    assert desenvolver({"$defs": {}, "additionalProperties": False, "properties": datos}, sch) == datos
    # solo el esquema: error claro
    for eco in (sch, inline_schema(sch), {"$defs": {}, "additionalProperties": False,
                                          "properties": inline_schema(sch)["properties"]}):
        with pytest.raises(AgentError) as e:
            desenvolver(eco, sch)
        assert "devolviste el ESQUEMA" in e.value.errors[0]


def test_gptoss_cortado_no_usa_el_razonamiento(monkeypatch):
    from factory import llm
    m = load_models(Path("examples/demo"))
    enviado = {}

    def post(host, path, body, timeout):
        enviado.update(body)
        return {"message": {"content": "", "thinking": '{"type": "object", "properties": {}}'},
                "done_reason": "length"}
    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm, "ensure_from_config", lambda cfg: None)
    meta = {}
    assert llm.chat(m, "Coder", "hola", schema={"type": "object"}, meta=meta) == ""
    assert meta["cortado"] and enviado["think"] == "low" and "format" not in enviado
    assert m.llm_for("Director de Imagen")[0] == "gemma"


def test_arte_adulto_sin_pies_y_hires():
    from factory.artistas import adulto, resolver_checkpoint, sin_pies
    b = sin_pies("1girl, cat ears, paw pads, animal paws, cat paws, grey hair")
    assert "paw" not in b and "cat ears" in b and "grey hair" in b
    assert "mature female" in adulto("1girl, grey hair") and "mature male" in adulto("1boy")
    job = ImageJob("p", "n", 832, 1216, 28, 5.5, 1, "x.safetensors", hires=1.5)
    g = build_graph(job)
    assert g["9"]["inputs"]["scale_by"] == 1.5 and g["7"]["inputs"]["images"] == ["12", 0]
    assert g["11"]["inputs"]["denoise"] == 0.4
    g2 = build_graph(ImageJob("p", "n", 832, 1216, 28, 5.5, 1, "x", init_image=Path("a.png"), hires=1.5), "s.png")
    assert "9" not in g2 and g2["7"]["inputs"]["images"] == ["6", 0]
    disp = ["Illustrious-XL-v2.0.safetensors", "noobai/NoobAI-XL-v1.1.safetensors"]
    assert resolver_checkpoint("NoobAI-XL-v1.1.safetensors", disp) == disp[1]
    assert resolver_checkpoint("noobai.safetensors", ["noobaiXLNAIXL_epsilonPred11Version.safetensors"])
    assert resolver_checkpoint("otro.safetensors", disp) is None


def test_rehacer_arte(tmp_path):
    from factory.orquestador import rehacer_arte
    root, fab, out = make(tmp_path, fake_llm())
    assert fab.correr() == 0
    assert (root / "assets" / "manifest.json").exists()
    pasos = rehacer_arte(root)
    assert "hojas_referencia" in pasos and "art_spec" not in pasos
    assert not (root / "assets" / "manifest.json").exists()
    assert list((root / "assets").glob("viejo_*/assets_manifest.json"))
    p = Pipeline.load(root / "state" / "pipeline.json")
    assert p.get("arte").status == "pending"
