import socket
import stat
import sys

import pytest

from factory import comfyui_runtime as cr
from factory import servicio
from factory.models import ModelsConfig

FAKE_PY = """#!/bin/sh
exec {py} -c '
import http.server, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/system_stats" else 404); self.end_headers(); self.wfile.write(b"{{}}")
    def do_POST(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
' "$@"
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    d = tmp_path / "ComfyUI"
    (d / ".venv" / "bin").mkdir(parents=True)
    (d / "main.py").write_text("")
    py = d / ".venv" / "bin" / "python"
    py.write_text(FAKE_PY.format(py=sys.executable))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setattr(servicio, "LOG_DIR", tmp_path / "logs")
    yield ModelsConfig(comfyui_host=f"http://127.0.0.1:{free_port()}", comfyui_dir=str(d))
    cr.stop_comfyui()


def test_starts_frees_and_stops(cfg):
    assert not cr.is_up(cfg.comfyui_host)
    assert cr.ensure_comfyui(cfg, espera=15) is True
    assert cr.is_up(cfg.comfyui_host)
    assert cr.ensure_comfyui(cfg) is False
    cr.free_vram(cfg)                       # no falla
    assert cr.stop_comfyui() is True
    assert not cr.is_up(cfg.comfyui_host)


def test_missing_install_explains(cfg, tmp_path):
    bad = cfg.model_copy(update={"comfyui_dir": str(tmp_path / "nada")})
    with pytest.raises(cr.ComfyUIUnavailable, match="comfyui_dir"):
        cr.ensure_comfyui(bad)


def test_auto_off(cfg):
    off = cfg.model_copy(update={"comfyui_auto": False})
    with pytest.raises(cr.ComfyUIUnavailable, match="comfyui_auto"):
        cr.ensure_comfyui(off)


def test_custom_command(cfg):
    c = cfg.model_copy(update={"comfyui_comando": "~/ai/comfyui.sh --lowvram"})
    cmd, cwd = cr.comando(c)
    assert cmd[0].endswith("/ai/comfyui.sh") and cmd[1] == "--lowvram" and cwd is None
