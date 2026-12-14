"""Bounded local work queue. No model decisions, coordinates or identifiers in status messages."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock
from urllib.error import URLError

from .. import api
from ..timestamps import utc_seconds

MAX_FILES = 6
MAX_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class Workspace:
    out: Path
    archive: Path
    terrain: Path | None
    backend: str
    workers: int


def parameters(fields, n, settings):
    if not 1 <= n <= MAX_FILES:
        raise ValueError("请一次选择 1–6 个本地文件")
    mode = fields.get("mode", "sound")
    if mode not in ("sound", "near", "joint"):
        raise ValueError("请选择检查方式")
    if fields.get("recover", "0") not in ("0", "1") or fields.get("fetch", "0") not in ("0", "1"):
        raise ValueError("无法读取选项")
    params = dict(recover_short=fields.get("recover") == "1", backend=settings.backend, workers=settings.workers)
    if mode == "sound":
        if fields.get("fetch") == "1":
            raise ValueError("仅检查声音时不能启用下载")
        return params
    source = fields.get("clock")
    if source == "manual":
        times = fields.getlist("start")
        if len(times) != n:
            raise ValueError("请为每个文件提供一个录制时刻")
        try:
            for t in times:
                utc_seconds(t)
        except (ValueError, OverflowError, OSError) as exc:
            raise ValueError("请核对每段录音的日期、时间和时区") from exc
        params["starts"] = times
    elif source == "metadata":
        params["use_creation_time"] = True
    else:
        raise ValueError("核对航迹需选择时间来源")
    if mode == "near" and n != 1:
        raise ValueError("区域核对只接受一个文件")

    def value(name):
        try:
            return float(fields.get(name, ""))
        except ValueError as exc:
            raise ValueError("请填完整时间差范围或区域信息") from exc

    area = (value("lat"), value("lon")) if mode == "near" else None
    delay = fields.get("delay", "auto")
    if delay not in ("auto", "live", "custom"):
        raise ValueError("时间差设置无效")
    lag = (value("low"), value("high")) if delay == "custom" else None
    if lag and not (-600 <= lag[0] <= lag[1] <= 600):
        raise ValueError("网页的时间差范围限于前后 600 秒")
    params.update(
        api.options(
            near=area,
            radius_km=value("radius") if area else None,
            live=delay == "live",
            lag=lag,
            step=1 if lag else None,
        )
    )
    params.update(archive=settings.archive, terrain=settings.terrain, fetch=fields.get("fetch") == "1")
    return params


class Busy(RuntimeError):
    """The single active slot and the waiting slot are both occupied."""


class Jobs:
    """Serialise GPU access. At most one extra upload can wait, with bounded status retention."""

    def __init__(self, settings):
        self.settings = settings
        self.work = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dopgeo")
        self.slots = BoundedSemaphore(2)
        self.lock = Lock()
        self.records = OrderedDict()

    def _set(self, key, state, text, **details):
        with self.lock:
            self.records[key] = dict(state=state, message=text, **details)
            if len(self.records) > 64:
                oldest = next(k for k, x in self.records.items() if x["state"] in ("done", "failed"))
                del self.records[oldest]

    def get(self, key):
        with self.lock:
            return self.records.get(key)

    def submit(self, files, params):
        if not self.slots.acquire(blocking=False):
            raise Busy("已有两个任务，请等前一个完成后重试")
        key = token_hex(16)
        folder = None
        try:
            folder = TemporaryDirectory(prefix="dopgeo-input-")
            paths = []
            for i, item in enumerate(files):
                path = Path(folder.name) / f"stream-{i}"
                item.save(path)
                if not path.stat().st_size:
                    raise ValueError("文件为空，请重新选择")
                paths.append(path)
            self._set(key, "queued", "等待分析")
            self.work.submit(self._run, key, folder, paths, params)
        except BaseException:
            self.slots.release()
            if folder:
                folder.cleanup()
            with self.lock:
                self.records.pop(key, None)
            raise
        return key

    def _run(self, key, folder, paths, params):
        def notify(line):
            self._set(key, "running", line)

        try:
            with folder:
                notify("读取音频")
                data = api.analyze(paths, self.settings.out / key, progress=notify, **params)
            self._set(key, "done", "分析完成", selected=data["selected"], searched=data["search"] is not None)
        except (URLError, TimeoutError, ConnectionError):
            self._set(key, "failed", "航迹或地形读取失败，请核对网络和缓存后重试")
        except (ValueError, FileNotFoundError):
            self._set(key, "failed", "无法读取媒体或核对数据。请检查音轨、时间和索引完整性")
        except Exception:
            # Never send exception text, local paths, uploads or a traceback to the browser.
            self._set(key, "failed", "分析未完成。请检查 FFmpeg、磁盘空间和计算后端，或用命令行诊断")
        finally:
            self.slots.release()

    def close(self):
        self.work.shutdown(wait=True)
