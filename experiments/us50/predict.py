"""Predict without accessing any ground-truth files. Retain per-pair checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from dopgeo.backend import resolve
from dopgeo.joint import Settings
from dopgeo.retrieval.batch import BatchInput, prefetch
from dopgeo.retrieval.profiles import profile, waveform_frames
from dopgeo.retrieval.terrain import Terrain
from dopgeo.retrieval.trace import TraceFrames
from dopgeo.retrieval.tracks import Bank


def freeze(path, data):
    payload = json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode()
    # A killed process leaves at most an unreferenced partial file. Hard links
    # publish atomically and, unlike replace(), cannot overwrite a racing worker.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as temp:
        tmp = Path(temp.name)
        try:
            temp.write(payload)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return hashlib.sha256(payload).hexdigest()


def load_inputs(pair, args, cfg):
    frames, banks = [], []
    for entry in pair:
        name = entry["name"]
        with np.load(args.inputs / (name + ".npz")) as data:
            if args.profile == "trace":
                frames.append(TraceFrames.from_samples(data["t"], data["f"], cfg, data["coverage"]))
            else:
                if "duration_s" in entry and entry["duration_s"] != len(data["x"]) / int(data["sr"]):
                    raise ValueError("实际波形长度与录音清单不一致")
                frames.append(waveform_frames(args.profile, name, data["x"], int(data["sr"]), cfg))
        banks.append(Bank.load(args.banks / args.mode / (name + ".npz")))
        if "duration_s" in entry and banks[-1].duration != entry["duration_s"]:
            raise ValueError("窗口时长与预取航迹不匹配")
    shifts = np.array([entry["epoch"] - b.epoch for entry, b in zip(pair, banks, strict=True)])
    if len(set(shifts)) != 1 or abs(shifts[0]) != (3600 if args.mode == "control" else 0):
        raise ValueError("缓存的航迹时间与输入不一致")
    return banks, frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "banks", "terrain", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--mode", choices=["utc", "control"], required=True)
    p.add_argument("--backend", choices=["gpu", "cpu", "auto"], default="gpu")
    p.add_argument(
        "--profile",
        choices=(
            "v1",
            "fine",
            "carrier",
            "carrier-path",
            "carrier-fine",
            "explore",
            "motion",
            "harmonic",
            "dense",
            "trace",
            "broad",
            "ridge",
            "coherent",
            "autotrace",
            "softcap",
            "partials",
            "adaptive",
            "uncapped",
        ),
        default="v1",
    )
    p.add_argument("--first-pair", type=int, default=1, help="本机负责的第一对，编号从 1 开始")
    p.add_argument("--last-pair", type=int, help="本机负责的最后一对，含该编号")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--prefetch", type=int, default=1, choices=range(5), help="CPU 预取深度，0 关闭")
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        p.error("分片编号超出范围")
    cfg = Settings(delay_min_s=0, delay_max_s=0, c=340, max_range_m=25000)
    be = resolve(args.backend)
    plan = profile(args.profile)
    terrain = Terrain(str(args.terrain), 7)
    fine = Terrain(str(args.terrain), 10)
    dest = args.out / args.mode
    dest.mkdir(parents=True, exist_ok=True)
    pairs = json.loads((args.inputs / "queries.json").read_text())
    print(f"STEP {args.mode} · {be.describe()}", flush=True)
    end = len(pairs) if args.last_pair is None else args.last_pair
    if not 1 <= args.first_pair <= end <= len(pairs):
        p.error("样本范围超出清单")
    todo = []
    for seq, pair in enumerate(pairs, 1):
        if not args.first_pair <= seq <= end or (seq - 1) % args.parts != args.part:
            continue
        path = dest / f"{seq:02}.json"
        if path.exists():
            data = json.loads(path.read_bytes())
            prev = data["plan"]
            prev.setdefault("boundary_retries", 0)
            prev.setdefault("motion", "reported")
            prev.setdefault("harmonic_weight", 0.0)
            if (
                data.get("profile", args.profile) != args.profile
                or data["pair"] != seq
                or data["mode"] != args.mode
                or prev != json.loads(json.dumps(asdict(plan)))
                or data["cfg"] != asdict(cfg)
            ):
                raise ValueError("断点数据与实验不匹配")
            continue
        todo.append((seq, pair, path))
    start = perf_counter()

    def prepare(item):
        return BatchInput.load(lambda: load_inputs(item[1], args, cfg), plan)

    with closing(prefetch(todo, prepare, depth=args.prefetch)) as stream:
        for i, ((seq, _, path), item) in enumerate(stream, 1):
            if (args.out / ("pause-" + args.mode)).exists():
                print(f"STEP {args.mode} · 暂停，下次从第 {seq} 组恢复", flush=True)
                return
            tag = f"{args.profile} · {args.mode} · {seq}/{end}"
            print(f"STEP {tag} · {sum(map(len, item.banks)):,} 段候选", flush=True)
            info = item.predict(
                terrain,
                fine,
                cfg,
                plan,
                be,
                log=lambda s, tag=tag: print(f"STEP {tag} · {s['distinct_cells']:,} 格细化", flush=True),
            )
            digest = freeze(
                path,
                dict(
                    pair=seq,
                    mode=args.mode,
                    profile=args.profile,
                    backend=be.to_dict(),
                    plan=asdict(plan),
                    cfg=asdict(cfg),
                    prediction=info,
                ),
            )
            remaining = (len(todo) - i) * (perf_counter() - start) / i
            print(
                f"STEP {args.mode} · 已冻结 {i}/{len(todo)} · 第 {seq} 对 · 约剩 {remaining:.0f}s · {digest[:12]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
