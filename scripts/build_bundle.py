"""Build a handoff from a clean installed wheel and approved aggregates only.

The demo is always generated here. No directory supplied by a researcher is
copied recursively and no previous run or local machine metadata is included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .source import revision as source_revision
from .source import source_paths

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Xbang0222/doparc"
OVERVIEW = ("index.html", "field.csv", "summary.json")
DEMO = ("index.html", "cases.csv", "study.json")
NOTEBOOK = "colab.ipynb"
PERFORMANCE = ROOT / "results/performance/cluster/runtime-20261214.json"
WHEEL = re.compile(r"dopgeo-(\d+\.\d+\.\d+)-py3-none-any\.whl")

# Run outside the checkout. Compare every installed runtime file, including
# the web templates, with the supplied wheel before producing a demonstration.
VERIFY = """
import sys
import zipfile
from pathlib import Path
import dopgeo
from dopgeo.api import recording_schema
if recording_schema()["properties"]["schema"]["const"] != "dopgeo.recording/1":
    raise SystemExit("Missing or incompatible analysis schema")
package = Path(dopgeo.__file__).resolve().parent
if not package.is_relative_to(Path(sys.prefix).resolve()) or dopgeo.__version__ != sys.argv[2]:
    raise SystemExit("Install the release wheel in a clean virtual environment")
with zipfile.ZipFile(sys.argv[1]) as wheel:
    files = [n for n in wheel.namelist() if n.startswith("dopgeo/") and not n.endswith("/")]
    if "dopgeo/__init__.py" not in files:
        raise SystemExit("Wheel has no runtime")
    for name in files:
        if (package.parent / name).read_bytes() != wheel.read(name):
            raise SystemExit("Installed package differs from release wheel")
"""


def timing_html(data):
    """Use the recorded stage boundaries. The execution interval already includes scoring."""
    rows = []
    for name, expected, entry in zip(("A100", "A100 ＋ L4"), ("coldsolo", "coldpair"), data["cold"], strict=True):
        stages = [entry[k] for k in ("prep_s", "transfer_s", "execution_s", "between_steps_s")]
        if entry["id"] != expected or not abs(sum(stages) - entry["elapsed_s"]) <= 0.005:
            raise ValueError("整批耗时与分段不符")
        rows.append((name, stages, entry["elapsed_s"]))
    repeat = data["reuse"]["wall_s"]
    rows.append(("双机复用", [0, 0, repeat, 0], repeat))
    limit = max(total for _, _, total in rows)
    bars = []
    table = []
    for label, values, total in rows:
        bar = "".join(
            f'<i class="{kind}" style="width:{100 * value / limit:.3f}%"></i>'
            for kind, value in zip(("prep", "send", "compute", "pause"), values, strict=True)
        )
        bars.append(f'<div class="times">{label}<span aria-hidden="true">{bar}</span><b>{total:.1f} 秒</b></div>')
        cells = "".join(f"<td>{value:.1f}</td>" if value else "<td>—</td>" for value in values)
        table.append(f"<tr><th>{label}</th>{cells}</tr>")
    return (
        "".join(bars)
        + '<details><summary>各阶段用时（秒）</summary><div class="run-table"><table><thead><tr>'
        + "<th>机器</th><th>准备</th><th>分发</th><th>连接至合并</th><th>间隔</th></tr></thead><tbody>"
        + "".join(table)
        + "</tbody></table></div></details>"
    )


def render(version, wheel, revision, overview, demo, performance):
    groups = demo["groups"]
    if [(g["suite"], g["kind"]) for g in groups] != [("demo", "tone"), ("demo", "background")]:
        raise ValueError("交接包只能使用生成的配对合成示例")
    chart = groups[0]["cases"][0]["charts"][0]
    if not chart or "pixels" not in chart:
        raise ValueError("合成示例缺少第一段过飞频谱")
    page = (ROOT / "scripts/handoff/index.html").read_text(encoding="utf-8")
    values = {
        "TIMING": timing_html(performance),
        "VERSION": version,
        "WHEEL": wheel,
        "REVISION": revision,
        "SHORT": revision[:12],
        "REPO": REPO,
        "ROWS": str(len(overview["real"])),
        "CHARTS": (ROOT / "src/dopgeo/reporting/charts.js").read_text(encoding="utf-8"),
        "EVIDENCE": json.dumps(chart, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c"),
    }
    return re.sub(r"__([A-Z]+)__", lambda m: values[m[1]], page).encode()


def notebook(version: str, wheel: str, digest: str, revision: str) -> bytes:
    """Bind a plain, output-free Colab template to this exact wheel."""
    template = (ROOT / "scripts/handoff" / NOTEBOOK).read_text(encoding="utf-8")
    values = {"VERSION": version, "WHEEL": wheel, "SHA256": digest, "REVISION": revision}
    for key, value in values.items():
        token = "__" + key + "__"
        if token not in template:
            raise ValueError(f"笔记本缺少版本占位符 {key}")
        template = template.replace(token, value)
    doc = json.loads(template)
    if doc["nbformat"] != 4 or not doc["cells"]:
        raise ValueError("交接包需要有效的 Colab 笔记本")
    for cell in doc["cells"]:
        if cell.get("outputs") or cell.get("execution_count") is not None or cell.get("attachments"):
            raise ValueError("请清除笔记本的运行记录、附件与输出")
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), NOTEBOOK, "exec")
    return template.encode()


def verify_runtime(wheel: Path, revision: str, root: Path = ROOT) -> None:
    """A local helper next to the package must never silently ship in a handoff."""
    if source_revision(root) != revision:
        raise ValueError("提交号与源码不符")
    expected = {
        p.relative_to("src").as_posix(): root / p for p in source_paths(root) if p.parts[:2] == ("src", "dopgeo")
    }
    with ZipFile(wheel) as z:
        actual = [n for n in z.namelist() if n.startswith("dopgeo/") and not n.endswith("/")]
        if not expected or sorted(actual) != sorted(expected):
            raise ValueError("安装包运行时与源码清单不符")
        if any(z.read(n) != path.read_bytes() for n, path in expected.items()):
            raise ValueError("安装包内容与源码不符")


def build(python: Path, wheel: Path, out: Path, revision: str) -> None:
    if not re.fullmatch("[a-f0-9]{40}", revision) or not (match := WHEEL.fullmatch(wheel.name)):
        raise ValueError("需要完整 Git 提交号及纯 Python wheel")
    version = match[1]
    python = python.absolute()  # Never resolve a venv's symlink back to its base Python.
    wheel = wheel.resolve(strict=True)
    if out.exists():
        raise FileExistsError("请为交接包指定新的目录")
    if wheel.name != match[0]:
        raise ValueError("请选择未改名的安装包")
    verify_runtime(wheel, revision)
    env = dict(os.environ, DOPGEO_NATIVE="off", DOPGEO_BACKEND="cpu", MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp).resolve()

        def run(*args):
            subprocess.run([python, "-I", *args], cwd=work, env=env, timeout=180, check=True)

        run("-c", VERIFY, wheel, version)
        run("-m", "dopgeo", "doctor", "--require", "web")
        run("-m", "dopgeo", "demo", "--out", "demo", "--backend", "cpu")
        files = {
            wheel.name: wheel.read_bytes(),
            "doparc.png": (ROOT / "src/dopgeo/web/doparc.png").read_bytes(),
            "CITATION.cff": (ROOT / "CITATION.cff").read_bytes(),
            "SECURITY.md": (ROOT / "SECURITY.md").read_text(encoding="utf-8").replace(
                "](CONTRIBUTING.md)", f"]({REPO}/blob/{revision}/CONTRIBUTING.md)"
            ).encode(),
            "performance.json": PERFORMANCE.read_bytes(),
            "recording.schema.json": (ROOT / "src/dopgeo/reporting/recording.schema.json").read_bytes(),
            **{f"demo/{name}": (work / "demo" / name).read_bytes() for name in DEMO},
            **{f"overview/{name}": (ROOT / "results/overview" / name).read_bytes() for name in OVERVIEW},
        }
        files[NOTEBOOK] = notebook(version, wheel.name, hashlib.sha256(files[wheel.name]).hexdigest(), revision)
        files["index.html"] = render(
            version,
            wheel.name,
            revision,
            json.loads(files["overview/summary.json"]),
            json.loads(files["demo/study.json"]),
            json.loads(files["performance.json"]),
        )
        files["SHA256SUMS"] = "".join(
            f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
        ).encode()
        stage = work / "package"
        stage.mkdir()
        for name, data in files.items():
            dest = stage / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(data)
        verify(stage)
        stage.rename(out)


def verify(folder: Path):
    """Check every byte and reject unexpected files before an artifact upload."""
    expected = {"index.html", "SECURITY.md", "CITATION.cff", "performance.json", "SHA256SUMS", NOTEBOOK}
    expected.update(("recording.schema.json", "doparc.png"))
    expected.update("demo/" + n for n in DEMO)
    expected.update("overview/" + n for n in OVERVIEW)
    wheels = [p for p in folder.iterdir() if WHEEL.fullmatch(p.name)]
    if len(wheels) != 1:
        raise ValueError("交接包需要一个纯 Python wheel")
    expected.add(wheels[0].name)
    if any(p.is_symlink() for p in folder.rglob("*")) or {
        p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
    } != expected:
        raise ValueError("交接包缺少文件或包含额外文件")
    with ZipFile(wheels[0]) as zf:
        version = WHEEL.fullmatch(wheels[0].name)[1]
        metadata = {"METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD"}
        for entry in zf.namelist():
            parts = entry.split("/")
            if len(parts) == 2 and parts[0] == f"dopgeo-{version}.dist-info" and parts[1] in metadata:
                continue
            if parts[0] != "dopgeo" or ".." in parts or "\\" in entry or len(parts) < 2:
                raise ValueError("wheel 内出现非运行时文件")
    lines = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    if lines != [
        f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}" for n in sorted(expected - {"SHA256SUMS"})
    ]:
        raise ValueError("交接包校验失败")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", type=Path, required=True)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build(args.python, args.wheel, args.out, args.revision)
    verify(args.out)
    print(f"STEP 交接包核验通过 · {args.out}")
