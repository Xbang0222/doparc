"""Run trusted notebook cells outside the checkout, with only the companion wheel and a silent WAV."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import wave
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .build_bundle import NOTEBOOK, WHEEL, notebook, verify


def check(folder: Path, python: Path, revision: str):
    verify(folder)
    wheel = next(p for p in folder.iterdir() if WHEEL.fullmatch(p.name))
    template = notebook(WHEEL.fullmatch(wheel.name)[1], wheel.name, sha256(wheel.read_bytes()).hexdigest(), revision)
    if (folder / NOTEBOOK).read_bytes() != template:
        raise ValueError("笔记本与本次生成的模板不符")
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(template)["cells"] if c["cell_type"] == "code"}
    assert list(cells) == ["start", "demo", "recording", "finish"]
    env = dict(os.environ, DOPGEO_BACKEND="cpu", PIP_DISABLE_PIP_VERSION_CHECK="1")
    with TemporaryDirectory(prefix="dopgeo-notebook-") as tmp:
        base = Path(tmp)
        command = [str(python.absolute()), "-I", "-c"]
        # A bad transfer must abort before even attempting to install the wheel.
        target = base / wheel.name
        target.write_bytes(b"wrong wheel")
        bad = subprocess.run(command + [cells["start"]], cwd=base, env=env, timeout=30, capture_output=True, text=True)
        assert bad.returncode and "安装包校验失败" in bad.stderr
        assert not list(base.glob("dopgeo-*/lib"))
        shutil.copyfile(wheel, target)
        with wave.open(str(base / "安静 对照.wav"), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(30 * 8000 * 2))

        source = "\n\n".join(cells.values())
        source += '\nassert report.is_file() and report.parent == demo and not list(work.glob("audio-*"))\n'
        source += cells["recording"].replace('media_path = ""', 'media_path = "安静 对照.wav"')
        source += """
assert finding["selected"] == 0 and finding["search"] is None and finding["candidate"] is None
assert report.is_file() and not (report.parent / "private-ranking.json").exists()
assert "安静 对照.wav" not in report.read_text(encoding="utf-8")
assert (lib / "dopgeo" / "__init__.py").is_file()
assert health["ok"] and health["git_rev"] == env["DOPGEO_GIT_REV"]
"""
        subprocess.run(command + [source], cwd=base, env=env, timeout=180, check=True)
    print("STEP Colab 快速上手通过 · 拒绝错包、临时安装、合成对照、跳过录音、静音与报告")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    check(args.folder, args.python, args.revision)
