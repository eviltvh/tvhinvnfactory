import socket
import stat
import sys

import pytest

from factory import ollama_runtime as rt

FAKE = """#!{py}
# Ollama falso: responde /api/version en el puerto de OLLAMA_HOST.
import http.server, os
port = int(os.environ["OLLAMA_HOST"].rsplit(":", 1)[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"version":"0"}}')
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_ollama(tmp_path, monkeypatch):
    exe = tmp_path / "ollama"
    exe.write_text(FAKE.format(py=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setattr(rt, "LOG_DIR", tmp_path / "logs")
    yield f"http://127.0.0.1:{free_port()}"
    rt.stop_ollama()


def test_starts_when_down_and_stops(fake_ollama):
    host = fake_ollama
    assert not rt.is_up(host)
    assert rt.ensure_ollama(host, stop_on_exit=False, wait=10) is True
    assert rt.is_up(host) and rt.started_by_us()
    assert rt.ensure_ollama(host) is False          # ya corre: no arranca otro
    assert rt.stop_ollama() is True
    assert not rt.started_by_us()


def test_auto_off_raises(fake_ollama):
    with pytest.raises(rt.OllamaUnavailable, match="ollama_auto"):
        rt.ensure_ollama(fake_ollama, auto=False)


def test_remote_host_is_not_started():
    with pytest.raises(rt.OllamaUnavailable, match="local"):
        rt.ensure_ollama("http://10.255.255.1:11434", wait=1)


def test_missing_binary(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(rt.OllamaUnavailable, match="pacman"):
        rt.ensure_ollama(f"http://127.0.0.1:{free_port()}")
