"""Supported entry points. Importing this module does not start a server or access the network."""

from typing import TYPE_CHECKING

from .analyze import LOCAL_CLOCK, analyze
from .catalog import PROFILES
from .retrieval.clock import ClockPlan
from .retrieval.regional import Area

__all__ = [
    "Area", "ClockPlan", "analyze", "default_archive", "prepare_days", "options",
    "recording_schema", "scan_pcm", "PROFILES",
]


if TYPE_CHECKING:
    from .preparation import default_archive, prepare_days


def __getattr__(name):
    # Only archive users need pandas, Arrow and download helpers.
    if name in {"default_archive", "prepare_days"}:
        from . import preparation

        return getattr(preparation, name)
    raise AttributeError(name)


def scan_pcm(samples, *, sample_rate: int, recover_short: bool = False, curves: bool = False) -> dict:
    """Run the standalone Rust screen on one 10–210 s mono floating-point window.

    The result corresponds to one native CLI window without its file index
    or offset. A candidate still requires independent flight-track evidence.
    """
    import json

    import numpy as np

    from .acceleration import native

    if type(sample_rate) is not int or sample_rate != 8000:
        raise ValueError("请先将音频转换成 8000 Hz 单声道")
    if type(curves) is not bool or type(recover_short) is not bool:
        raise TypeError("curves 和 recover_short 应为布尔值")
    data = np.asarray(samples)
    if data.ndim != 1 or data.dtype.kind != "f" or not 10 * sample_rate <= data.size <= 210 * sample_rate:
        raise ValueError("需要 10–210 秒的一维浮点音频")
    if not np.isfinite(data).all() or np.max(np.abs(data)) > 1e6:
        raise ValueError("音频含无效样本")
    module = native()
    if not hasattr(module, "scan_json"):
        raise RuntimeError("scan_pcm 需要启用 dopgeo-native 0.2.0 或更新版。通用录音分析可用 analyze()。")
    result = json.loads(module.scan_json(data.astype(np.float32, copy=False), recover_short))
    if not curves:
        for item in result["tracks"]:
            item.pop("frequency_hz")
            item.pop("observed")
    return result


def recording_schema() -> dict:
    """Return a fresh JSON Schema for analyze() and analysis.json, even outside the source tree."""
    import json
    from importlib.resources import files

    return json.loads(files("dopgeo.reporting").joinpath("recording.schema.json").read_bytes())


def options(
    *,
    near: tuple[float, float] | list[float] | None = None,
    radius_km: float | None = None,
    live: bool = False,
    lag: tuple[float, float] | list[float] | None = None,
    step: float | None = None,
    fine: float | None = None,
) -> dict:
    """Translate command-line or web inputs with identical units, validation and default clocks."""
    if radius_km is not None and near is None:
        raise ValueError("半径需要配合区域中心使用")
    if live and lag is not None:
        raise ValueError("直播与手动时间差只能选一项")
    area = None
    if near is not None:
        lat, lon = near
        area = Area(lat, lon, 4000.0 if radius_km is None else 1000.0 * radius_km)
    default = LOCAL_CLOCK if area else ClockPlan()
    low, high = (0.0, 60.0) if live else lag if lag is not None else (default.low, default.high)
    coarse = step if step is not None else default.step
    clock = ClockPlan(low, high, coarse, fine if fine is not None else min(default.fine, coarse))
    return dict(near=area, clock=clock)
