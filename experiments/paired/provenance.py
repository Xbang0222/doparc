"""Identity of the active runtime, plus read-only compatibility with the frozen v1 comparisons."""

from __future__ import annotations

import hashlib
from pathlib import Path

import dopgeo

V1_ADAPTER = "6077355732d3fc21a19d1c379ff35c234bede44e0d76847af7952e9cad1ee39e"
V1_RUNNER = "0764507ee692b4c091acd33dbf5191dc5c724985ce5608b343e141330112dfd6"
# The earliest runner did not normalise empty IDs on the external engine.
V1_INTERNAL = "01f5b41720bd56cf348dc57fee6e345cdae147e2bf23156f49163269fbfe51bc"


def core_digest(root=None):
    """Hash the Python implementation actually imported, not arbitrary checkout state."""
    folder = Path(root) if root else Path(dopgeo.__file__).resolve().parent
    h = hashlib.sha256()
    parts = sorted(folder.rglob("*.py"))
    if not parts:
        raise ValueError("未找到可核验的运行代码")
    for path in parts:
        rel = path.relative_to(folder).as_posix()
        h.update(rel.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def compatible(actual, expected):
    """For grading only. Neither the predictor nor its resume logic accepts an earlier signature."""
    if actual == expected:
        return True
    if actual.get("schema") != "dopgeo.matched/1" or expected.get("schema") != "dopgeo.matched/2":
        return False
    legacy = dict(expected, schema="dopgeo.matched/1", code=V1_RUNNER)
    legacy.pop("runtime", None)
    if legacy["dataset"] == "single" and legacy["engine"] != "dopplerprint":
        legacy["adapter"] = V1_ADAPTER
        if legacy["engine"] == "dopgeo" and actual.get("code") == V1_INTERNAL:
            legacy["code"] = V1_INTERNAL
    return actual == legacy
