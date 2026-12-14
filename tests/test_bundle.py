"""The offline artifact uses an explicit file list and no arbitrary run directories."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.build_bundle import (
    DEMO,
    NOTEBOOK,
    OVERVIEW,
    PERFORMANCE,
    notebook,
    render,
    timing_html,
    verify,
    verify_runtime,
)
from scripts.source import MANIFEST, SCHEMA


def sample_bundle(root):
    for folder, names in [("demo", DEMO), ("overview", OVERVIEW)]:
        (root / folder).mkdir()
        for name in names:
            (root / folder / name).write_text("fixture")
    for name in ("SECURITY.md", "CITATION.cff", "performance.json", "index.html", "recording.schema.json", NOTEBOOK):
        (root / name).write_text("fixture")
    (root / "doparc.png").write_bytes(b"fixture")
    with ZipFile(root / "dopgeo-0.4.0-py3-none-any.whl", "w") as zf:
        zf.writestr("dopgeo/__init__.py", "")
    (root / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n"
            for p in sorted(root.rglob("*"))
            if p.is_file()
        )
    )


def test_handoff_rejects_stray_or_tampered_files(tmp_path):
    sample_bundle(tmp_path)
    verify(tmp_path)
    other = tmp_path / "demo/private-ranking.json"
    other.touch()
    with pytest.raises(ValueError, match="额外"):
        verify(tmp_path)
    other.unlink()
    (tmp_path / "index.html").write_text("changed")
    with pytest.raises(ValueError, match="校验"):
        verify(tmp_path)


def test_notebook_contains_only_fresh_source_and_the_expected_digest():
    data = notebook("1.2.3", "test.whl", "a" * 64, "b" * 40)
    assert b"__SHA256__" not in data and b"__WHEEL__" not in data
    assert b"test.whl" in data and b"a" * 64 in data and b"b" * 40 in data
    cells = json.loads(data)["cells"]
    assert len({c["id"] for c in cells}) == len(cells)
    for cell in cells:
        assert not cell.get("outputs") and not cell.get("attachments")
    start = next(c for c in cells if c["id"] == "start")
    code = "".join(start["source"])
    assert code.index("hashlib.sha256") < code.index("subprocess.run")
    assert "--no-index" in code and "--target" in code


def test_template_requires_fresh_demo_and_escapes_inline_json():
    metrics = json.loads(PERFORMANCE.read_bytes())
    fixture = {"groups": [{"suite": "demo", "kind": "tone", "cases": [{"charts": [{"pixels": "</script>"}]}]}]}
    with pytest.raises(ValueError, match="合成示例"):
        render("1.0.0", "a.whl", "a" * 40, {"real": []}, fixture, metrics)
    fixture["groups"].append({"suite": "demo", "kind": "background"})
    page = render("1.0.0", "a.whl", "a" * 40, {"real": []}, fixture, metrics)
    assert b"__WHEEL__" not in page
    assert b"\\u003c/script>" in page
    metrics["cold"][0]["transfer_s"] += 1
    with pytest.raises(ValueError, match="分段"):
        timing_html(metrics)


def test_release_wheel_must_match_versioned_sources(tmp_path):
    package = tmp_path / "src/dopgeo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_bytes(b"v1")
    (package / "scratch.py").write_bytes(b"private")
    sha = "a" * 40
    checksums = {"src/dopgeo/__init__.py": hashlib.sha256(b"v1").hexdigest()}
    (tmp_path / MANIFEST).write_text(json.dumps({"schema": SCHEMA, "revision": sha, "sha256": checksums}))
    wheel = tmp_path / "demo.whl"
    with ZipFile(wheel, "w") as z:
        z.writestr("dopgeo/__init__.py", b"v1")
    verify_runtime(wheel, sha, tmp_path)
    with pytest.raises(ValueError, match="提交号"):
        verify_runtime(wheel, "b" * 40, tmp_path)
    with ZipFile(wheel, "a") as z:
        z.writestr("dopgeo/scratch.py", b"private")
    with pytest.raises(ValueError, match="清单不符"):
        verify_runtime(wheel, sha, tmp_path)
    with ZipFile(wheel, "w") as z:
        z.writestr("dopgeo/__init__.py", b"v2")
    with pytest.raises(ValueError, match="内容"):
        verify_runtime(wheel, sha, tmp_path)


def test_extra_file_in_wheel_metadata_is_rejected(tmp_path):
    sample_bundle(tmp_path)
    with ZipFile(next(tmp_path.glob("*.whl")), "a") as z:
        z.writestr("dopgeo-0.4.0.dist-info/private.log", "private")
    with pytest.raises(ValueError, match="非运行时文件"):
        verify(tmp_path)
