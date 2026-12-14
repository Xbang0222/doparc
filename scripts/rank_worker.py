"""Resident Colab ranker. The controller supplies only integer IDs and fixed clock modes.

Launch through dispatch_colab.py. No remote shell, paths or Python expressions are
accepted on the JSON channel. Each spawned process owns one CUDA context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from queue import Queue
from threading import Thread
from time import perf_counter

import numpy as np

from dopgeo.backend import Backend, resolve
from dopgeo.joint import Settings
from dopgeo.retrieval.batch import BatchInput
from dopgeo.retrieval.clock import Clip, ClockPlan, search_clock
from dopgeo.retrieval.profiles import waveform_frames
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.tracks import time_slice
from dopgeo.store import FlightStore
from experiments.us50.cache import continuous_index, date, shift_for
from experiments.us50.predict import freeze, profile
from experiments.us50.verify_replay import digest

PROTOCOL = "dopgeo.worker/1"


def fingerprint(root, files):
    h = hashlib.sha256()
    for path in sorted(files):
        name = str(path.relative_to(root)).encode()
        h.update(len(name).to_bytes(8, "big") + name + path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def revision():
    root = Path(__file__).resolve().parents[1]
    scripts = [root / "experiments/us50" / x for x in ("cache.py", "predict.py", "verify_replay.py")]
    return fingerprint(root, [*scripts, Path(__file__).resolve(), *(root / "src/dopgeo").rglob("*.py")])


def send(kind, **data):
    payload = json.dumps(dict(type=kind, **data), allow_nan=False, separators=(",", ":"))
    print("DGR1 " + payload, flush=True)


def incoming(messages):
    try:
        while raw := sys.stdin.buffer.readline(2049):
            if len(raw) > 2048 or not raw.endswith(b"\n"):
                raise ValueError("无效数据帧")
            req = json.loads(raw)
            if req.get("type") == "stop":
                break
            messages.put(req)
    finally:
        messages.put(None)


def valid_duration(samples, rate, seconds):
    """Accept only a whole-sample match, allowing for the rounding of a JSON duration."""
    if rate <= 0 or samples <= 0 or type(seconds) not in (int, float) or not np.isfinite(seconds):
        return False
    return samples / rate == seconds


class Runtime:
    def __init__(self, root, terrain, method, backend, workers):
        self.root = root
        self.queries = json.loads((root / "input/queries.json").read_bytes())
        self.continuous = continuous_index(root / "compact", root / "input/queries.json")
        self.clock = ClockPlan(-30, 30) if method == "clock30" else None
        self.features = "v1" if self.clock else method
        self.plan = profile(self.features)
        if self.clock and not self.continuous:
            raise ValueError("共享时钟检索需要包含跨日支撑的连续航迹")
        self.method = method
        self.cfg = Settings(delay_max_s=0, c=340.0, max_range_m=25000.0)
        self.terrain = Terrain(str(terrain), 7)
        self.fine = Terrain(str(terrain), 10)
        self.backend = backend if isinstance(backend, Backend) else resolve(backend)
        if isinstance(backend, str) and backend != "auto" and self.backend.name != backend:
            raise ValueError("环境变量覆盖了工作进程指定的计算后端")
        paths = sorted((root / "compact").glob("*.json"))
        if not paths:
            raise ValueError("没有找到按时窗封存的航迹索引")

        def load(path):
            manifest = json.loads(path.read_bytes())
            if manifest.get("limits") != {"max_gap_s": 60, "c": 340, "max_range_m": 25000}:
                raise ValueError("索引范围与请求不兼容")
            return (FlightStore(path.with_suffix(".parquet")), manifest["utc_windows"])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            self.stores = dict(zip((p.stem for p in paths), pool.map(load, paths), strict=True))

    def clips(self, i, mode):
        if mode not in ("utc", "control") or type(i) is not int or not 1 <= i <= len(self.queries):
            raise ValueError("任务编号或时钟无效")
        pair = self.queries[i - 1]
        delta = 0 if mode == "utc" else (3600 if self.continuous else shift_for(pair))
        if delta is None:
            raise ValueError("两段不具备同一天内的共同对照延迟")
        clips = []
        pad = self.clock.high if self.clock else 0
        for entry in pair:
            name = entry["name"]
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError("非预期输入名")
            with np.load(self.root / "input" / (name + ".npz"), allow_pickle=False) as z:
                x, sr = z["x"], int(z["sr"])
            seconds = entry["duration_s"]
            if not valid_duration(len(x), sr, seconds):
                raise ValueError("波形时长不匹配")
            epoch = entry["epoch"] + delta
            _, spans = self.stores[date(entry["epoch"] if self.continuous else epoch)]
            if not any(a <= epoch - 140 - pad and b >= epoch + seconds + 65 + pad for a, b in spans):
                raise ValueError("缩减库未覆盖任务所需的完整时间")
            clips.append(Clip(name, epoch, seconds, waveform_frames(self.features, name, x, sr, self.cfg)))
        return tuple(clips)

    def banks(self, i, clips, lag):
        # A cross-midnight partition is keyed to the *original* recording day,
        # never to the candidate offset or to the shifted control's date.
        return [
            time_slice(
                self.stores[date(e["epoch"] if self.continuous else c.epoch)][0],
                c.epoch - lag,
                c.duration,
                c=self.cfg.c,
                max_range_m=self.cfg.max_range_m,
            )
            for e, c in zip(self.queries[i - 1], clips, strict=True)
        ]

    def load(self, i, mode):
        clips = self.clips(i, mode)
        return self.banks(i, clips, 0), [c.frames for c in clips]

    def stage(self, i, mode):
        if self.clock:
            return self.clips(i, mode)
        return BatchInput.load(lambda: self.load(i, mode), self.plan)

    def rank(self, item, i, mode):
        if self.clock:

            def progress(phase, n, total, lag, value):
                if n == 1 or n % 3 == 0 or n == total:
                    part = "粗搜" if phase == "coarse" else "细搜"
                    print(f"STEP 共享延迟 · {mode} · 第 {i} 对 · {part} {n}/{total}", file=sys.stderr, flush=True)

            result = search_clock(
                item,
                lambda clips, lag: self.banks(i, clips, lag),
                self.terrain,
                self.fine,
                cfg=self.cfg,
                clock=self.clock,
                plan=self.plan,
                backend=self.backend,
                progress=progress,
            )
            stats = result["stats"]
            stats["seconds"] = stats.pop("search_seconds")
        else:
            result = item.predict(self.terrain, self.fine, self.cfg, self.plan, self.backend)
        return dict(
            pair=i,
            mode=mode,
            profile=self.method,
            backend=self.backend.to_dict(),
            cfg=asdict(self.cfg),
            plan=asdict(self.plan),
            prediction=result,
            **({"clock": asdict(self.clock)} if self.clock else {}),
        )


def _initialize(args, backend):
    global _resident
    if backend.is_gpu:
        # The remaining 28% covers contexts, libraries and device sort scratch.
        os.environ["CUPY_GPU_MEMORY_LIMIT"] = f"{72 // args.lanes}%"
    _resident = Runtime(args.root, args.terrain, args.profile, backend, 1)


def _complete(runtime, path, i, mode, item=None):
    if path.exists():
        row = json.loads(path.read_bytes())
        recovered = True
    else:
        item = item if item is not None else runtime.stage(i, mode)
        row = runtime.rank(item, i, mode)
        recovered = False
        try:
            freeze(path, row)
        except FileExistsError:
            old = json.loads(path.read_bytes())
            if digest(old["prediction"]) != digest(row["prediction"]):
                raise ValueError("并发恢复的候选不一致") from None
            row = old
    if row["pair"] != i or row["mode"] != mode or row["profile"] != runtime.method:
        raise ValueError("缓存任务编号不符")
    return dict(row=row, signature=digest(row["prediction"]), recovered=recovered)


def _rank(path, i, mode):
    begin = perf_counter()
    return dict(_complete(_resident, path, i, mode), wall_s=perf_counter() - begin)


def _request(req, count, cache):
    i, mode = req["pair"], req["mode"]
    if (
        req.get("type") != "run"
        or type(i) is not int
        or not 1 <= i <= count
        or type(req["lease"]) is not int
        or req["lease"] <= 0
        or mode not in ("utc", "control")
    ):
        raise ValueError("调度请求无效")
    return i, mode, cache / f"{mode}-{i:03}.json"


def _parallel(args, cache, backend, count, step):
    """One SSH stream, bounded requests, out-of-order delivery, no CUDA fork."""
    events = Queue(maxsize=2 * args.lanes + 4)
    pending = {}
    reader = Thread(target=incoming, args=(events,), daemon=True)
    reader.start()
    with ProcessPoolExecutor(
        max_workers=args.lanes, mp_context=mp.get_context("spawn"), initializer=_initialize, initargs=(args, backend)
    ) as pool:
        while (event := events.get()) is not None:
            if isinstance(event, tuple):
                lease, future = event
                req = pending.pop(lease)
                send("result", lease=lease, **future.result())
                step(f"已交付 {req['mode']} 第 {req['pair']} 对 · {args.lanes} 路")
                continue
            i, mode, path = _request(event, count, cache)
            lease = event["lease"]
            if lease in pending or len(pending) >= args.lanes + 1:
                raise ValueError("超出约定请求数量或任务凭据重复")
            pending[lease] = event
            step(f"{args.lanes} 路 · {mode} · 第 {i} 对")
            pool.submit(_rank, path, i, mode).add_done_callback(lambda f, key=lease: events.put((key, f)))


def worker(args):
    start = perf_counter()

    def step(msg):
        print("STEP " + msg, file=sys.stderr, flush=True)

    step("检查输入和版本")
    inputs = fingerprint(
        args.root,
        [
            *(args.root / "input").glob("*.npz"),
            args.root / "input/queries.json",
            *(args.root / "compact").glob("*.parquet"),
            *(args.root / "compact").glob("*.json"),
        ],
    )
    code = revision()
    backend = resolve(args.backend)
    if backend.name != args.backend:
        raise ValueError("工作进程后端与指定后端不同")
    if args.lanes > 1 and backend.is_gpu and 0.72 * backend.mem_total / args.lanes < 2**31:
        raise ValueError("并发数过大，每进程显存预算不足 2 GiB")
    queries = json.loads((args.root / "input/queries.json").read_bytes())
    count = len(queries)
    # Durations are input metadata only. Neither search scores nor answers enter scheduling.
    seconds = [max(1, round(sum(e["duration_s"] for e in pair))) for pair in queries]
    if args.lanes == 1:
        runtime = Runtime(args.root, args.terrain, args.profile, backend, args.workers)
    cache = args.root / "dispatch" / inputs / code / args.profile / args.run
    cache.mkdir(parents=True, exist_ok=True)
    send(
        "ready",
        protocol=PROTOCOL,
        code=code,
        inputs=inputs,
        device=backend.device or "CPU",
        count=count,
        seconds=seconds,
        lanes=args.lanes,
        startup_s=perf_counter() - start,
    )
    step("已验证输入，等待分配")
    if args.lanes > 1:
        _parallel(args, cache, backend, count, step)
        send("end")
        return
    messages = Queue(maxsize=4)
    jobs = Queue(maxsize=3)
    reader = Thread(target=incoming, args=(messages,), daemon=True)
    reader.start()

    def submit(pool):
        try:
            while (request := messages.get()) is not None:
                i, mode, path = _request(request, count, cache)
                future = None if path.exists() else pool.submit(runtime.stage, i, mode)
                jobs.put((request, path, future))
        finally:
            jobs.put(None)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="stage") as pool:
        producer = Thread(target=submit, args=(pool,), daemon=True)
        producer.start()
        while (entry := jobs.get()) is not None:
            req, path, future = entry
            i, mode = req["pair"], req["mode"]
            begin = perf_counter()
            step(f"{args.profile} · {mode} · 第 {i} 对")
            item = None if future is None else future.result()
            info = _complete(runtime, path, i, mode, item)
            send("result", lease=req["lease"], **info, wall_s=perf_counter() - begin)
            del item, info
            step(f"已交付 {mode} 第 {i} 对")
            del entry, future
        producer.join(timeout=2.0)
    step("队列已交还")
    send("end")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--terrain", type=Path, default=Path("/content/terrain"))
    parser.add_argument("--profile", choices=("v1", "dense", "motion", "carrier-path", "clock30"), default="v1")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--lanes", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if not args.run or not args.run.replace("-", "").isalnum() or not 1 <= args.workers <= 12:
        parser.error("批次或并行度不合法")
    try:
        worker(args)
    except BrokenPipeError:
        # The coordinator will reassign unconfirmed leases on disconnect.
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        sys.exit(1)
