import stat

from factory import doctor


def _fake_smi(tmp_path, monkeypatch, total):
    exe = tmp_path / "nvidia-smi"
    exe.write_text(f"#!/bin/sh\necho 'NVIDIA GeForce RTX 4060 Ti, {total}, 300, 580.1'\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def test_gpu_16gb_ok(tmp_path, monkeypatch):
    _fake_smi(tmp_path, monkeypatch, 16380)
    c = doctor._gpu()
    assert c.ok is True and "4060 Ti" in c.detail


def test_gpu_8gb_warns(tmp_path, monkeypatch):
    _fake_smi(tmp_path, monkeypatch, 8188)
    assert doctor._gpu().ok is None


def test_renpy_sdk_from_env(tmp_path, monkeypatch):
    (tmp_path / "renpy.sh").write_text("#!/bin/sh\n")
    monkeypatch.setenv("RENPY_SDK", str(tmp_path))
    assert doctor._renpy(None).ok is True
    monkeypatch.setenv("RENPY_SDK", str(tmp_path / "no"))
    assert doctor._renpy(None).ok is False
