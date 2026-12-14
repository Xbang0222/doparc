"""Keep the version of a delivered study independent of the recipient's Git directory."""

import hashlib
import json
import os
import shutil
import subprocess

import pytest

from dopgeo import provenance
from scripts.source import source_paths


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.delenv("DOPGEO_GIT_REV", raising=False)
    root = tmp_path / "outer" / "delivered"
    path = root / "src" / "dopgeo" / "provenance.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"runtime")
    (root / "pyproject.toml").write_bytes(b"")
    monkeypatch.setattr(provenance, "__file__", str(path))
    return root


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgSign=false", *args],
        cwd=repo,
        text=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    ).strip()


def make_checkout(repo):
    if not shutil.which("git"):
        pytest.skip("real nested Git repository needs Git")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "--allow-empty", "-qm", "fixture")
    return git(repo, "rev-parse", "HEAD")


def test_enclosing_repository_cannot_claim_the_archive(project):
    outer = make_checkout(project.parent)
    assert provenance.recorded_revision() is None
    sha = "2" * 40
    hashes = {"src/dopgeo/provenance.py": hashlib.sha256(b"runtime").hexdigest()}
    manifest = {"schema": provenance.SCHEMA, "revision": sha, "sha256": hashes}
    (project / provenance.MANIFEST).write_text(json.dumps(manifest))
    assert provenance.recorded_revision() == sha != outer
    (project / "src/dopgeo/provenance.py").write_text("changed")
    assert provenance.recorded_revision() is None


def test_explicit_checkout_ignores_inherited_git_environment(project, monkeypatch):
    outer = make_checkout(project.parent)
    head = make_checkout(project)
    monkeypatch.setenv("GIT_DIR", str(project.parent / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(project.parent))
    assert provenance.recorded_revision() == head != outer
    assert {p.as_posix() for p in source_paths(project)} == {"src/dopgeo/provenance.py", "pyproject.toml"}
    (project / "pyproject.toml").write_text("changed")
    assert provenance.recorded_revision() is None
    monkeypatch.setenv("DOPGEO_GIT_REV", "00112233")
    assert provenance.recorded_revision() == "00112233"
    with pytest.raises(ValueError, match="有改动"):
        provenance.revision(project)


def test_wheel_does_not_probe_unrelated_git_or_leak_an_unexpected_override(project, monkeypatch):
    module = project / ".venv/lib/python/site-packages/dopgeo/provenance.py"
    monkeypatch.setattr(provenance, "__file__", str(module))
    assert provenance.recorded_revision() is None
    monkeypatch.setenv("DOPGEO_GIT_REV", "not a commit")
    assert provenance.recorded_revision() is None
    monkeypatch.setenv("DOPGEO_GIT_REV", "bb33cc1")
    assert provenance.recorded_revision() == "bb33cc1"
