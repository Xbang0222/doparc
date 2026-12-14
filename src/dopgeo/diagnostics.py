"""Offline environment checks shared by the CLI and deployment smoke tests."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

from . import __version__
from .acceleration import native
from .backend import resolve
from .catalog import CHECKS
from .provenance import recorded_revision

CORE = ("numpy", "scipy", "pandas", "pyarrow", "matplotlib", "pillow", "filelock")


def _packages(names):
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def _executable(command):
    binary = shutil.which(command)
    if binary is None:
        return None
    try:
        probe = subprocess.run([binary, "-version"], capture_output=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    fields = probe.stdout.split()
    if fields[:2] == [command.encode(), b"version"] and len(fields) >= 3:
        return fields[2].decode("ascii", errors="replace")[:64]
    return None


def _imports(*modules):
    try:
        for name in modules:
            importlib.import_module(name)
    except Exception:
        # Third-party loaders can include usernames and library paths in errors.
        return False
    return True


def diagnose(require=()):
    """Check readiness without reading recordings, credentials or remote archives."""
    required = {"core", *require}
    if unknown := required.difference({"core", *CHECKS}):
        raise ValueError(f"未知检查项 {sorted(unknown)}")
    if "web" in required:
        required.add("media")
    checks = {}

    def add(name, ok, hint, **details):
        checks[name] = dict(ready=ok, required=name in required, hint=None if ok else hint, **details)

    libs = _packages((*CORE, "tomli") if sys.version_info[:2] == (3, 10) else CORE)
    add(
        "core",
        all(libs.values()) and _imports("dopgeo.api", "pyarrow.parquet", "pandas", "PIL", "matplotlib"),
        "在源码目录执行 uv sync --locked，或安装项目的 Python wheel。",
        packages=libs,
    )
    binaries = {binary: _executable(binary) for binary in ("ffmpeg", "ffprobe")}
    add("media", all(binaries.values()), "安装 FFmpeg，确认 ffmpeg 和 ffprobe 都能在 PATH 中运行。", **binaries)
    web = _packages(("flask", "waitress"))
    add(
        "web",
        all(web.values()) and _imports("flask", "waitress"),
        "用 uv sync --locked --extra web 安装网页依赖。",
        packages=web,
    )

    try:
        extension = native()
    except (ImportError, ValueError, RuntimeError, OSError):
        extension = None
        required.add("native")
    add(
        "native",
        extension is not None,
        "安装匹配的 dopgeo-native wheel，或设 DOPGEO_NATIVE=off 使用 NumPy。",
        version=getattr(extension, "__version__", None),
    )

    try:
        backend = resolve()
    except (ValueError, RuntimeError, OSError):
        backend = None
        required.add("gpu")
    hint = (
        "当前 DOPGEO_BACKEND=cpu。改成 auto 或 gpu 才会检测 CUDA。"
        if backend and backend.requested == "cpu"
        else "检查 NVIDIA 驱动和匹配 CUDA 版本的 CuPy。无显卡可用 DOPGEO_BACKEND=cpu。"
    )
    add(
        "gpu",
        bool(backend and backend.is_gpu),
        hint,
        device=backend.device if backend else None,
        memory_bytes=backend.mem_total if backend else None,
    )
    return {
        "schema": "dopgeo.doctor/1",
        "version": __version__,
        "git_rev": recorded_revision(),
        "python": platform.python_version(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "cpu_count": os.cpu_count(),
        "backend": backend.name if backend else None,
        "checks": checks,
        "ok": all(r["ready"] or not r["required"] for r in checks.values()),
    }
