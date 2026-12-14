"""A paired run should fail loudly on numerical drift or a silent NumPy fallback."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_native import paired


def test_native_benchmark_checks_dispatch_and_restores_environment(monkeypatch):
    monkeypatch.setenv("DOPGEO_NATIVE", "auto")
    module = SimpleNamespace(lookup=lambda: np.ones(2))
    order = []

    def evaluate():
        mode = os.environ["DOPGEO_NATIVE"]
        order.append(mode)
        return module.lookup() if mode == "on" else np.ones(2)

    report = paired(module, "lookup", evaluate, 2)
    assert order == ["off", "on", "off", "on", "on", "off"]
    assert os.environ["DOPGEO_NATIVE"] == "auto"
    assert report["native_calls_per_input"] == 1
    assert all(len(values) == 2 for values in report["trials_ms"].values())


def test_native_benchmark_rejects_a_bypassed_or_different_kernel():
    module = SimpleNamespace(lookup=lambda: np.ones(2))
    with pytest.raises(RuntimeError, match="did not use"):
        paired(module, "lookup", lambda: np.ones(2), 2)

    def different():
        return module.lookup() if os.environ["DOPGEO_NATIVE"] == "on" else np.zeros(2)

    with pytest.raises(AssertionError):
        paired(module, "lookup", different, 2)
