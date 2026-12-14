"""Optional native loops. The original numerical path remains available on every host."""

from __future__ import annotations

import importlib
import os
from functools import lru_cache

API_VERSION = 1


@lru_cache(maxsize=2)
def _load(required: bool):
    try:
        module = importlib.import_module("dopgeo_native")
    except ModuleNotFoundError as exc:
        if exc.name != "dopgeo_native":
            raise
        if required:
            raise RuntimeError("已要求 Rust 加速，请先安装兼容的 dopgeo-native 扩展") from exc
        return None
    if getattr(module, "API_VERSION", None) != API_VERSION:
        raise RuntimeError("dopgeo-native 接口版本不匹配，请更新扩展或设置 DOPGEO_NATIVE=off")
    return module


def native():
    """Return the supported extension, respecting an explicit reference-only run."""
    mode = os.environ.get("DOPGEO_NATIVE", "auto").strip().lower()
    if mode == "off":
        return None
    if mode not in ("on", "auto"):
        raise ValueError("DOPGEO_NATIVE 应为 auto、on 或 off")
    return _load(mode == "on")
