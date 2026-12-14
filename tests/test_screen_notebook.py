"""Check the no-install recording notebook without accessing Colab or the network."""

import io
import json
import platform
import re
import subprocess
import sys
import urllib.request
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/screen.ipynb"
EXECUTABLE = b"standalone CLI test double"


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = {c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
    assert not any(c.get("outputs") or c.get("execution_count") is not None for c in nb["cells"])
    startup, count = re.subn(r'"[a-f0-9]{64}"', f'"{sha256(EXECUTABLE).hexdigest()}"', cells["setup"])
    assert count == 1
    cells["setup"] = startup.replace('dir="/content"', f"dir={str(tmp_path)!r}")
    calls, frames, downloads = [], [], []
    view = ModuleType("IPython.display")
    view.display = lambda data, raw: frames.append(data["text/html"])
    colab = ModuleType("google.colab")
    colab.files = SimpleNamespace(download=downloads.append, upload=lambda **kw: pytest.fail("unexpected picker"))
    monkeypatch.setitem(sys.modules, "IPython.display", view)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    def retrieve(url, timeout):
        assert url.startswith("https://github.com/Xbang0222/doparc/releases/download/v")
        assert url.endswith("-linux-x86_64")
        return io.BytesIO(EXECUTABLE)

    def command(args, **kwargs):
        assert not kwargs.get("shell")
        assert Path(args[0]).read_bytes() == EXECUTABLE
        assert args[-3:-1] == ["--html", "--out"]
        calls.append(args)
        Path(args[-1]).write_text("<html>test</html>")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(urllib.request, "urlopen", retrieve)
    monkeypatch.setattr(subprocess, "run", command)
    return SimpleNamespace(
        cells=cells,
        files=colab.files,
        calls=calls,
        frames=frames,
        downloads=downloads,
        scope={},
    )


def test_demo_uses_no_uploads_or_installation(notebook):
    for cell in notebook.cells.values():
        exec(cell, notebook.scope)
    assert len(notebook.calls) == len(notebook.frames) == 1
    assert notebook.calls[0][1] == "demo"
    assert 'sandbox=""' in notebook.frames[0] and "&lt;html&gt;" in notebook.frames[0]
    assert not notebook.downloads


def test_runtime_file_and_cancelled_selection(notebook, tmp_path):
    clip = tmp_path / "two words 录音.mp4"
    clip.write_bytes(b"test")
    cells, scope = notebook.cells, notebook.scope
    exec(cells["setup"], scope)
    media = cells["screen"].replace('source = "合成演示"', 'source = "云端已有文件"')
    exec(media.replace('runtime_path = ""', f"runtime_path = {str(clip)!r}"), scope)
    assert notebook.calls[0][1:4] == ["scan", "--recover-short", str(clip.resolve())]
    assert clip.exists() and scope["report"].is_file()
    notebook.files.upload = lambda **kw: {}
    exec(cells["screen"].replace('source = "合成演示"', 'source = "从设备上传"'), scope)
    assert scope["report"] is None and len(notebook.calls) == 1
    with pytest.raises(RuntimeError, match="第 2 步"):
        exec(cells["download"].replace("download_report = False", "download_report = True"), scope)
    assert not notebook.downloads


@pytest.mark.parametrize("success", [True, False])
def test_uploaded_copies_removed_even_on_failure(notebook, monkeypatch, success):
    cells, scope = notebook.cells, notebook.scope
    exec(cells["setup"], scope)
    copies = []

    def upload(target_dir):
        for name in ("one.wav", "two (1).wav"):
            path = Path(target_dir) / name
            path.write_bytes(b"test")
            copies.append(path)
        return {str(p): p.read_bytes() for p in copies}

    notebook.files.upload = upload
    src = cells["screen"].replace('source = "合成演示"', 'source = "从设备上传"')
    if success:
        exec(src, scope)
        assert notebook.calls[0][3:-3] == list(map(str, copies))
        exec(cells["download"].replace("download_report = False", "download_report = True"), scope)
        assert notebook.downloads == [str(scope["report"])]
    else:
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 1, stderr="bad"))
        with pytest.raises(RuntimeError, match="bad"):
            exec(src, scope)
        assert scope["report"] is None
    assert len(copies) == 2 and all(not p.exists() for p in copies)


def test_corrupt_program_never_runs(notebook, monkeypatch):
    cells, scope = notebook.cells, notebook.scope
    exec(cells["setup"], scope)
    scope["binary"].write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="已变化"):
        exec(cells["screen"], scope)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad bytes"))
    with pytest.raises(RuntimeError, match="校验失败"):
        exec(cells["setup"], scope)
    assert not scope["binary"].exists() and not notebook.calls
