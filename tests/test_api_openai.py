"""Modelos por API compatible con OpenAI, contra un servidor falso en 127.0.0.1."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from factory import llm
from factory.models import ModelsConfig, Models, load_models


class Fake:
    def __init__(self):
        self.requests = []          # (path, headers, body)
        self.reject_schema = False  # simula un servidor sin json_schema
        self.fail_first = 0         # cuántos 503 devolver antes de responder
        self.content = '{"lineas": [{"quien": "Mara", "texto": "Hola"}]}'
        self.finish = "stop"
        self.models = ["qwen/qwen4-35b-a3b-uncensored", "otro/modelo"]


def make_server(fake: Fake):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            fake.requests.append((self.path, dict(self.headers), None))
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": i} for i in fake.models]})
            else:
                self._send(404, {"error": "no"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append((self.path, dict(self.headers), body))
            if self.path != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "not found"}})
            if fake.fail_first:
                fake.fail_first -= 1
                return self._send(503, {"error": {"message": "ocupado"}})
            rf = body.get("response_format", {})
            if fake.reject_schema and rf.get("type") == "json_schema":
                return self._send(400, {"error": {"message": "response_format json_schema is not supported"}})
            self._send(200, {"choices": [{"message": {"role": "assistant", "content": fake.content},
                                          "finish_reason": fake.finish}],
                             "usage": {"prompt_tokens": 50, "completion_tokens": 20}})

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    llm._FORMATO_RECHAZADO.clear()
    fake = Fake()
    srv = make_server(fake)
    cfg = ModelsConfig.model_validate({
        "api": {"prueba": {"url": f"http://127.0.0.1:{srv.server_port}/v1", "clave_env": "CLAVE_FALSA"}},
        "llm": {"q": {"nombre": "qwen/qwen4-35b-a3b-uncensored", "api": "prueba", "reserva_salida": 777},
                "local": {"nombre": "gemma:12b"}},
        "roles": {"coder": "q", "scout": "local"},
    })
    models = Models(cfg, tmp_path / "state" / "modelos_activos.json", {})
    yield fake, models, tmp_path
    srv.shutdown()


SCHEMA = {"type": "object", "properties": {"lineas": {"type": "array"}}, "required": ["lineas"]}


def test_chat_goes_to_api_with_key_and_schema(api, monkeypatch):
    fake, models, _ = api
    monkeypatch.setenv("CLAVE_FALSA", "sk-123")
    meta = {}
    out = llm.chat(models, "Coder", "hola", schema=SCHEMA, meta=meta)
    assert json.loads(out)["lineas"][0]["quien"] == "Mara"
    path, headers, body = fake.requests[-1]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-123"
    assert body["model"] == "qwen/qwen4-35b-a3b-uncensored" and body["max_tokens"] == 777
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert meta["api"] == "prueba" and meta["tokens_prompt"] == 50 and meta["cortado"] is False


def test_secretos_toml_wins_over_env(api, monkeypatch):
    fake, models, root = api
    monkeypatch.setenv("CLAVE_FALSA", "sk-env")
    (root / "secretos.toml").write_text('[api.prueba]\nclave = "sk-secreto"\n')
    llm.chat(models, "Coder", "hola")
    assert fake.requests[-1][1]["Authorization"] == "Bearer sk-secreto"


def test_falls_back_when_schema_not_supported(api):
    fake, models, _ = api
    fake.reject_schema = True
    out = llm.chat(models, "Coder", "hola", schema=SCHEMA)
    assert "Mara" in out
    tipos = [b.get("response_format", {}).get("type") for p, h, b in fake.requests if b]
    assert tipos == ["json_schema", "json_object"]
    llm.chat(models, "Coder", "otra", schema=SCHEMA)     # ya no vuelve a probar json_schema
    assert fake.requests[-1][2]["response_format"]["type"] == "json_object"


def test_retries_on_503(api):
    fake, models, _ = api
    fake.fail_first = 2
    assert "Mara" in llm.chat(models, "Coder", "hola")


def test_think_tags_and_cut_answers(api):
    fake, models, _ = api
    fake.content = '<think>mmm</think>{"lineas": []}'
    assert llm.chat(models, "Coder", "x") == '{"lineas": []}'
    fake.content, fake.finish = "", "length"
    meta = {}
    assert llm.chat(models, "Coder", "x", meta=meta) == "" and meta["cortado"]


def test_http_error_is_oserror_with_hint(api, monkeypatch):
    fake, models, _ = api
    models.cfg.api["prueba"].url = models.cfg.api["prueba"].url.replace("/v1", "/nada")
    with pytest.raises(OSError, match="404"):
        llm.chat(models, "Coder", "x")


def test_verify_checks_api_models_and_skips_ollama(api, monkeypatch):
    fake, models, _ = api
    models.cfg.roles = {"coder": "q"}          # sin modelos de Ollama en uso
    monkeypatch.setattr(Models, "_verify_ollama", lambda *a: pytest.fail("no debe tocar Ollama"))
    monkeypatch.setattr("factory.comfyui_runtime.ensure_comfyui", lambda cfg: None)
    probs = [p for p in models.verify(timeout=0.5) if not p.startswith("no se pudo consultar ComfyUI")]
    assert probs == []
    models.cfg.llm["q"].nombre = "no/existe"
    assert any("no ofrece el modelo 'no/existe'" in p for p in models.verify(timeout=0.5))


def test_list_models_and_table(api):
    fake, models, _ = api
    assert llm.api_list_models(models, "prueba") == sorted(fake.models)
    t = models.table()
    assert "API prueba" in t and "Ollama" in t


def test_unknown_api_is_rejected():
    with pytest.raises(ValueError, match="no hay sección"):
        ModelsConfig.model_validate({"llm": {"x": {"nombre": "a", "api": "falta"}}})


def test_repo_profiles_are_valid(tmp_path):
    m = load_models(tmp_path)
    for prof in ("api_50gb", "api_gemma", "api_70b", "api_grande"):
        m.use_profile(prof)
        assert all(m.llm_for(r)[1].api for r in ("coder", "director_historia"))
    m.reset()
    assert not m.llm_for("coder")[1].api


def test_orquestador_skips_gpu_swap_for_api_steps(api):
    from factory.orquestador import Fabrica
    from factory.pipeline import Step
    _, models, root = api
    o = Fabrica.__new__(Fabrica)
    o.models = models
    assert o._por_api(Step(id="c", role="Coder", kind="llm", gpu="llm"))
    assert not o._por_api(Step(id="s", role="Scout", kind="llm", gpu="llm"))


def test_cli_probar(api, capsys, monkeypatch):
    from factory import cli
    fake, models, _ = api
    monkeypatch.setattr("factory.models.load_models", lambda root=None: models)
    assert cli.main(["api", "probar", "q"]) == 0
    out = capsys.readouterr().out
    assert "JSON OK" in out and "Mara: Hola" in out
    assert cli.main(["api", "listar", "--buscar", "qwen"]) == 0
    assert "qwen/qwen4-35b-a3b-uncensored" in capsys.readouterr().out
