"""Take over a clean revision without the original Git database or local runtime."""

import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.source import MANIFEST, SCHEMA, export, revision, stamp, verified_inventory


@pytest.fixture
def checkout(tmp_path):
    if not shutil.which("git"):
        pytest.skip("Git is needed only to exercise the exporter")
    root = tmp_path / "checkout"
    root.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args], check=True, cwd=root
        )

    git("init", "-q")
    (root / "说明.md").write_text("可复核的源码\n", encoding="utf-8")
    (root / "run.sh").write_bytes(b"#!/bin/sh\n")
    (root / "run.sh").chmod(0o755)
    git("add", "说明.md", "run.sh")
    git("-c", "commit.gpgSign=false", "commit", "-qm", "fixture")
    (root / "private.wav").write_bytes(b"local only")
    return root


def test_only_committed_files_round_trip_without_git(checkout, tmp_path):
    files = [Path("说明.md"), Path("run.sh")]
    sha = revision(checkout)
    archive = export(checkout, tmp_path / "out", files, "1.2.3")
    with ZipFile(archive) as z:
        assert z.comment.decode() == sha
        assert set(z.namelist()) == {"dopgeo-1.2.3/" + n for n in ["", "说明.md", "run.sh", MANIFEST]}
        assert z.getinfo("dopgeo-1.2.3/run.sh").external_attr >> 16 & 0o111
        z.extractall(tmp_path)
    copy = tmp_path / "dopgeo-1.2.3"
    assert verified_inventory(copy) == (sha, sorted(files))
    assert revision(copy) == sha
    with pytest.raises(FileExistsError):
        export(checkout, tmp_path / "out", files, "1.2.3")
    with pytest.raises(ValueError, match="Git 检出"):
        export(copy, tmp_path / "out", files, "1.2.3")
    (copy / "说明.md").write_text("changed")
    with pytest.raises(ValueError, match="清单不符"):
        revision(copy)
    (copy / "说明.md").unlink()
    with pytest.raises(ValueError, match="缺失"):
        verified_inventory(copy)


def test_export_refuses_dirty_or_mismatched_sources(checkout, tmp_path):
    with pytest.raises(ValueError, match="不一致"):
        export(checkout, tmp_path, [Path("run.sh")], "1.0.0")
    assert not list(tmp_path.glob("*.zip"))
    (checkout / "run.sh").write_text("changed")
    with pytest.raises(ValueError, match="有改动"):
        revision(checkout)
    with ZipFile(tmp_path / "wrong.zip", "w") as z:
        z.writestr("x/code", "v1")
    with pytest.raises(ValueError, match="不一致"):
        stamp(tmp_path / "wrong.zip", "x/", "a" * 40, [Path("code")])


@pytest.mark.parametrize("name", ["../private", "/outside", "a/../b", "nested\\bad", "link", MANIFEST])
def test_unpacked_manifest_cannot_follow_other_files(tmp_path, name):
    (tmp_path / "link").symlink_to(tmp_path / MANIFEST)
    data = {"schema": SCHEMA, "revision": "a" * 40, "sha256": {name: "0" * 64}}
    (tmp_path / MANIFEST).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="无效或缺失"):
        verified_inventory(tmp_path)


def test_receipt_does_not_assume_an_enclosing_repository(tmp_path):
    with pytest.raises(ValueError, match="Git 检出"):
        revision(tmp_path)
    (tmp_path / MANIFEST).write_text(json.dumps({"schema": "fake", "revision": "a" * 40, "sha256": {}}))
    with pytest.raises(ValueError, match="无效"):
        revision(tmp_path)
