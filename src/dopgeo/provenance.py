"""Resolve the runtime's own source revision without inheriting an enclosing repository."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

MANIFEST = "SOURCE.json"
SCHEMA = "dopgeo.source/1"


def verified_inventory(root: Path) -> tuple[str, list[Path]]:
    """Only the listed sources are verified. Local work, datasets and caches stay outside the manifest."""
    root = root.resolve()
    path = root / MANIFEST
    if not path.is_file() or path.is_symlink():
        raise ValueError("请使用 Git 检出或带 SOURCE.json 的源码包")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("无效的源码包清单")
    sha, files = data.get("revision"), data.get("sha256")
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha) or not isinstance(files, dict) or not files:
        raise ValueError("无效的源码包清单")
    paths = []
    for name, digest in files.items():
        rel = Path(name)
        source = root / rel
        if (
            not name
            or rel.is_absolute()
            or ".." in rel.parts
            or rel.as_posix() != name
            or name == MANIFEST
            or "\\" in name
            or source.resolve() != source
            or not source.is_file()
        ):
            raise ValueError(f"无效或缺失的源码文件 {name}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"源码文件与清单不符 {name}")
        paths.append(rel)
    return sha, paths


def source_git(root: Path, *args: str, timeout: int = 10) -> bytes:
    """Confine Git metadata and export commands to the supplied checkout."""
    root = root.resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.check_output(
        ["git", f"--git-dir={root / '.git'}", f"--work-tree={root}", *args],
        cwd=root,
        env=env,
        timeout=timeout,
        stderr=subprocess.PIPE,
    )


def revision(root: Path) -> str:
    """Strict release check. An operator override must never relabel a distribution."""
    if not (root / ".git").exists():
        return verified_inventory(root)[0]
    try:
        source_git(root, "diff", "--quiet", "HEAD", "--")
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 1:
            raise ValueError("已跟踪文件有改动，请从干净提交构建") from exc
        raise ValueError("无法核对 Git 工作目录") from exc
    return source_git(root, "rev-parse", "--verify", "HEAD").decode().strip()


def recorded_revision() -> str | None:
    """Best-effort provenance for a report. Unknown is preferable to an unrelated commit."""
    override = os.environ.get("DOPGEO_GIT_REV", "").strip()
    if override:
        return override if re.fullmatch("[0-9a-fA-F]{7,40}", override) else None
    package = Path(__file__).resolve().parent
    if package.name != "dopgeo" or package.parent.name != "src":
        return None
    root = package.parent.parent
    if not (root / "pyproject.toml").is_file():
        return None
    try:
        if (root / ".git").exists():
            source_git(root, "ls-files", "--error-unmatch", "src/dopgeo/provenance.py")
        return revision(root)
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError):
        return None
