"""Reduce transfers between VMs using only UTC windows. No geographic filtering."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def day(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).date().isoformat()


def windows(queries, *, continuous=False, clock_pad=0):
    if type(clock_pad) is not int or not 0 <= clock_pad <= 3600 or (clock_pad and not continuous):
        raise ValueError("时钟扩展需要连续索引，范围 0–3600 整秒")
    by_date = defaultdict(list)
    if not queries:
        raise ValueError("录音时间窗清单为空")
    for pair in queries:
        if not pair or any(not np.isfinite([e["epoch"], e["duration_s"]]).all() or e["duration_s"] <= 0 for e in pair):
            raise ValueError("无效的录音时间窗")
        shift = (
            3600
            if continuous
            else next((s for s in (3600, -3600) if all(day(e["epoch"]) == day(e["epoch"] + s) for e in pair)), None)
        )
        if shift is None:
            raise ValueError("没有可用的共同移时")
        for delta in (0, shift):
            for e in pair:
                t = e["epoch"] + delta
                # 25 km / 340 m/s, a 2 s margin and 60 s for a bracketing observation.
                # No leg can be interpolated across a gap longer than 60 seconds.
                by_date[day(e["epoch"] if continuous else t)].append(
                    (t - 140 - clock_pad, t + e["duration_s"] + 65 + clock_pad)
                )
    return by_date


def intervals(spans):
    result = []
    for lo, hi in sorted(spans):
        if lo >= hi or not np.isfinite([lo, hi]).all():
            raise ValueError("无效的缓存时间窗")
        if result and lo <= result[-1][1]:
            result[-1][1] = max(hi, result[-1][1])
        else:
            result.append([lo, hi])
    return np.asarray(result).reshape(-1, 2)


def covered_dates(spans):
    """Every UTC date touched by any padded interval, including its endpoints."""
    return sorted({day(i * 86400) for a, b in spans for i in range(int(a // 86400), int(b // 86400) + 1)})


def compact(days, dest, name, spans, *, continuous=False, queries_sha256=None):
    """Partition by original recording day. Include neighbours once per affected partition."""
    ranges = intervals(spans)
    names = covered_dates(ranges) if continuous else [name]
    path = dest / (name + ".parquet")
    manifest = path.with_suffix(".json")
    docs = {d: json.loads((days / (d + ".json")).read_bytes()) for d in names}
    parts = []
    totals = {}
    schema = pq.ParquetFile(days / (name + ".parquet")).schema_arrow
    manifest.unlink(missing_ok=True)
    with pq.ParquetWriter(
        path.with_suffix(".tmp"), schema, compression="zstd", compression_level=5, use_dictionary=["icao"]
    ) as f:
        for d in names:
            raw = pq.ParquetFile(days / (d + ".parquet"))
            if raw.metadata.num_rows != docs[d]["points"]:
                raise ValueError("日索引与清单不一致 " + d)
            points = 0
            for batch in raw.iter_batches(batch_size=250000):
                t = batch.column("t").to_numpy()
                i = np.searchsorted(ranges[:, 0], t, side="right") - 1
                mask = (i >= 0) & (t <= ranges[i, 1])
                if mask.any():
                    f.write_batch(batch.filter(pa.array(mask)))
                    points += int(mask.sum())
            parts.append(pq.read_table(days / (d + "_aircraft.parquet")))
            totals[d] = points
    points = sum(totals.values())
    if not points:
        raise ValueError("时间窗内没有数据")
    path.with_suffix(".tmp").replace(path)
    meta = pa.concat_tables(parts).to_pandas().drop_duplicates("icao", keep="first")
    pq.write_table(pa.Table.from_pandas(meta, preserve_index=False), dest / (name + "_aircraft.parquet"))
    doc = dict(
        docs[name],
        full_day_points=docs[name]["points"],
        points=points,
        utc_windows=ranges.tolist(),
        limits=dict(max_gap_s=60, c=340, max_range_m=25000),
    )
    if continuous:
        doc.update(
            utc_sources=totals,
            control_seconds=3600,
            partition="recording_day",
            queries_sha256=queries_sha256,
            aircraft=len(meta),
        )
    tmp = manifest.with_suffix(".partial")
    tmp.write_text(json.dumps(doc, indent=2))
    tmp.replace(manifest)
    print(f"STEP 时窗压缩 {name} · {points:,} 点 · {path.stat().st_size / 1e6:.1f} MB", flush=True)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(folder, names, pool):
    paths = [folder / (day + suffix) for day in sorted(names) for suffix in (".json", ".parquet", "_aircraft.parquet")]
    return dict(zip((p.name for p in paths), pool.map(_sha, paths), strict=True))


def _valid_cache(marker, identity, folder, names, pool):
    try:
        state = json.loads(marker.read_bytes())
        return (
            isinstance(state, dict)
            and state.get("source") == identity
            and state.get("output") == _files(folder, names, pool)
        )
    except (FileNotFoundError, ValueError):
        return False


def build(root, *, continuous=False, workers=3, clock_pad=0, reuse=False):
    """Only one controller may publish a given compact archive at once (Colab/Linux or macOS)."""
    import fcntl

    with (root / ".compact.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("已有任务在构建该索引") from exc
        return _build(root, continuous=continuous, workers=workers, clock_pad=clock_pad, reuse=reuse)


def _build(root, *, continuous, workers, clock_pad, reuse):
    folder = root / "compact"
    folder.mkdir(exist_ok=True)
    raw = (root / "input/queries.json").read_bytes()
    todo = windows(json.loads(raw), continuous=continuous, clock_pad=clock_pad)
    digest = hashlib.sha256(raw).hexdigest()
    existing = {p.stem for p in folder.glob("*.json")}
    if existing - set(todo):
        raise ValueError("目标目录存在其他批次的日期索引，请指定独立工作目录")
    marker = root / ".compact-cache.json"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if reuse:
            source_days = {d for spans in todo.values() for d in covered_dates(spans)} if continuous else set(todo)
            identity = dict(
                schema="dopgeo.compact/1",
                queries=digest,
                continuous=continuous,
                clock_pad=clock_pad,
                implementation=_sha(Path(__file__)),
                arrow=pa.__version__,
                days=_files(root / "days", source_days, pool),
            )
            if _valid_cache(marker, identity, folder, todo, pool):
                print(f"STEP 复用 {len(todo)} 天时间窗索引，输入与输出 SHA-256 一致", flush=True)
                return True
        marker.unlink(missing_ok=True)
        jobs = [
            pool.submit(compact, root / "days", folder, d, spans, continuous=continuous, queries_sha256=digest)
            for d, spans in sorted(todo.items())
        ]
        for j in jobs:
            j.result()
        if reuse:
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(source=identity, output=_files(folder, todo, pool)), sort_keys=True))
            tmp.replace(marker)
    return False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--continuous", action="store_true", help="含跨日支撑轨迹，所有对照统一向后移一小时")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--clock-pad", type=int, default=0, help="在原时和对照两侧保留的附加秒数")
    p.add_argument("--reuse", action="store_true", help="校验日期、时钟、程序和完整文件摘要后复用已有索引")
    args = p.parse_args()
    build(args.root, continuous=args.continuous, workers=args.workers, clock_pad=args.clock_pad, reuse=args.reuse)
