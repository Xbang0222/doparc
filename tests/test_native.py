"""Parity contract for the optional native implementation and its failure modes."""

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from dopgeo import acceleration, tones
from dopgeo.spectral import _sample_power

installed = pytest.mark.skipif(importlib.util.find_spec("dopgeo_native") is None, reason="optional Rust wheel")


@pytest.fixture(autouse=True)
def clear_load():
    acceleration._load.cache_clear()
    yield
    acceleration._load.cache_clear()


def test_native_modes(monkeypatch):
    def missing(_):
        raise ModuleNotFoundError(name="dopgeo_native")

    monkeypatch.setattr(acceleration.importlib, "import_module", missing)
    monkeypatch.setenv("DOPGEO_NATIVE", "auto")
    assert acceleration.native() is None
    monkeypatch.setenv("DOPGEO_NATIVE", "on")
    with pytest.raises(RuntimeError, match="dopgeo-native"):
        acceleration.native()
    monkeypatch.setenv("DOPGEO_NATIVE", "off")
    assert acceleration.native() is None
    monkeypatch.setenv("DOPGEO_NATIVE", "maybe")
    with pytest.raises(ValueError, match="DOPGEO_NATIVE"):
        acceleration.native()


def test_unusable_extension_is_visible(monkeypatch):
    monkeypatch.setenv("DOPGEO_NATIVE", "auto")
    monkeypatch.setattr(acceleration.importlib, "import_module", lambda _: SimpleNamespace(API_VERSION=0))
    with pytest.raises(RuntimeError, match="接口版本"):
        acceleration.native()

    def broken(_):
        raise ModuleNotFoundError(name="dependency")

    monkeypatch.setattr(acceleration.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError):
        acceleration.native()


@installed
@pytest.mark.parametrize("shape", [(1, 1), (1, 12), (7, 3), (39, 81), (512, 254)])
def test_ridge_velocity_changes_edges_and_ties(monkeypatch, shape):
    rng = np.random.default_rng(27)
    for weights in (np.ones(shape, "f"), rng.normal(size=shape).astype("f"), rng.integers(0, 3, shape).astype("f")):
        monkeypatch.setenv("DOPGEO_NATIVE", "off")
        reference = tones._path(weights)
        monkeypatch.setenv("DOPGEO_NATIVE", "on")
        np.testing.assert_array_equal(tones._path(weights), reference)


@installed
@pytest.mark.parametrize("frames", [1, 7, 8, 81, 127, 128, 129, 270])
def test_spectral_boundaries_counts_and_reduction(monkeypatch, frames):
    rng = np.random.default_rng(173)
    power = rng.uniform(0, 25, (63, frames)).astype("f")
    ratios = rng.uniform(0.55, 1.45, size=(23, frames))
    ratios[:4] = np.array([0.5, 1.5, 2.5, 0.0])[:, None]
    frequencies = np.arange(1.0, 69.0)
    for spacing in (1.0, 8000 / 8192):
        sc = SimpleNamespace(P=power[::-1], t=np.arange(frames), f0=3.0, df=spacing)
        monkeypatch.setenv("DOPGEO_NATIVE", "off")
        reference = _sample_power(ratios, sc, frequencies)
        monkeypatch.setenv("DOPGEO_NATIVE", "on")
        np.testing.assert_array_equal(_sample_power(ratios, sc, frequencies), reference)


@installed
def test_native_dimension_guards(monkeypatch):
    monkeypatch.setenv("DOPGEO_NATIVE", "on")
    core = acceleration.native()
    with pytest.raises(ValueError):
        core.gather(np.ones((1, 2)), np.ones(1), np.ones((3, 4), "f"), 0, 1)
    for rates in ([], [-1, 1], [0] * 256):
        with pytest.raises(ValueError):
            core.ridge_path(np.ones((5, 7), "f"), rates, [0.0] * len(rates), 0.48)
