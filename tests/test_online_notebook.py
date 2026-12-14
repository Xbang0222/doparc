"""Exercise the Colab installer with no network or real pip side effects."""

import io
import json
import re
import subprocess
import urllib.request
from hashlib import sha256
from pathlib import Path

import pytest
from packaging import tags

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/quickstart.ipynb"


def setup_cell():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "".join(next(cell["source"] for cell in cells if cell["id"] == "start"))


@pytest.mark.parametrize("compatible,requested", [(True, True), (True, False), (False, True)])
def test_colab_installs_only_verified_compatible_wheels(tmp_path, monkeypatch, compatible, requested):
    monkeypatch.chdir(tmp_path)
    available = [tags.Tag("cp310", "abi3", "manylinux_2_34_x86_64")] if compatible else []
    monkeypatch.setattr(tags, "sys_tags", lambda: iter(available))
    requests = []
    commands = []

    def download(url, timeout):
        assert url.startswith("https://github.com/Xbang0222/doparc/releases/download/v")
        requests.append(url.rsplit("/", 1)[-1])
        return io.BytesIO(b"fixture")

    def run(cmd, **kwargs):
        commands.append(cmd)
        info = {"version": "test", "backend": "cpu", "python": "test", "checks": {"native": {"version": None}}}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(info))

    monkeypatch.setattr(urllib.request, "urlopen", download)
    monkeypatch.setattr(subprocess, "run", run)
    src = setup_cell().replace("use_rust = True", f"use_rust = {requested}")
    scope = {}
    src, pins = re.subn(r'"[0-9a-f]{64}"', '"' + sha256(b"fixture").hexdigest() + '"', src)
    assert pins == 2
    exec(src, scope)
    native = compatible and requested
    assert requests == [scope["wheel"]] + ([scope["native_wheel"]] if native else [])
    install, doctor = commands
    assert "--no-index" in install and "--no-deps" in install and "--target" in install
    assert [Path(name).name for name in install if name.endswith(".whl")] == requests
    assert ("native" in doctor) == native
    assert scope["env"]["DOPGEO_NATIVE"] == ("on" if native else "off")


def test_colab_rejects_incorrect_bytes_before_installation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"wrong file"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("pip should not start"))
    with pytest.raises(ValueError, match="校验失败"):
        exec(setup_cell(), {})
    assert not list(tmp_path.rglob("*.whl"))
