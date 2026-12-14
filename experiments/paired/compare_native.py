"""Compare audio screening only on all 40 Pathak v2 clips. No positions or flight data."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from experiments.regional.common import save_once
from experiments.us50.prepare import RAW_MD5, check, epoch

ROOT = Path(__file__).resolve().parents[2]


def reference_one(item):
    # This branch is a fresh interpreter so startup and imports are included.
    from dopgeo.analyze import MIN_CURVE, screen_file
    from dopgeo.joint import Settings
    from dopgeo.media import decode

    i, path = item
    with TemporaryDirectory() as scratch:
        audio = decode(path, scratch, i)
        return [dict(
            file=i, start_s=w.start / 8000, duration_s=w.duration,
            candidate=w.info["quality"] >= MIN_CURVE,
            local_start_s=w.info.get("local", {}).get("start_s"),
            quality=w.info["quality"], tracks=w.info["tracks"],
        ) for w in screen_file(audio, Settings(), multiple=True, recover_short=True)]


def reference(files, jobs):
    items = list(enumerate(files, 1))
    if jobs == 1:
        results = list(map(reference_one, items))
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(reference_one, items))
    print(json.dumps([row for group in results for row in group], allow_nan=False))


def difference(left, right):
    if len(left) != len(right) or not left:
        raise ValueError("inconsistent number of windows")
    key = {
        (True, True): "both", (True, False): "python_only",
        (False, True): "rust_only", (False, False): "neither",
    }
    outcomes = dict.fromkeys(key.values(), 0)
    delta = []
    shifted = 0
    peaks = []
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("file", "start_s", "duration_s")):
            raise ValueError("different window boundaries")
        outcomes[key[a["candidate"], b["candidate"]]] += 1
        shifted += (a["local_start_s"] != b["local_start_s"])
        delta.append(abs(a["quality"]-b["quality"]))
        if a["candidate"] and b["candidate"]:
            peaks.append(max(abs(a["tracks"][0][k] - b["tracks"][0][k]) for k in ("first_hz", "last_hz")))
    return dict(windows=len(left), candidates=outcomes, local_window_changed=shifted,
                median_abs_score_delta=statistics.median(delta), max_abs_score_delta=max(delta),
                both_positive_max_endpoint_delta_hz=max(peaks, default=None))


def run(binary, inputs, out, repeats):
    check(inputs / "raw_flight_data.zip", RAW_MD5)
    files = sorted(inputs.resolve().glob("raw_flight_data/*/*/*.wav"), key=epoch)
    if len(files) != 40 or len({epoch(p) for p in files}) != 40:
        raise ValueError("expected 40 distinct Pathak v2 recordings")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg required")
    program = str(binary.resolve(strict=True))
    timing = {"numpy_1": [], "rust_1": [], "numpy_4": [], "rust_4": []}
    seen = {}
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        (scratch / "ffmpeg").symlink_to(Path(ffmpeg).resolve())
        ordinary = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (ROOT, ROOT / "src"))),
                        DOPGEO_NATIVE="off", DOPGEO_BACKEND="cpu", OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        isolated = {"PATH": tmp, "TMPDIR": tmp}
        for i in range(repeats):
            keys = list(timing)
            for key in keys[i % len(keys):] + keys[:i % len(keys)]:
                is_python = key.startswith("numpy_")
                cmd = ([sys.executable, "-m", "experiments.paired.compare_native", "--reference", key[-1]]
                       if is_python else [program, "scan", "--json", "--recover-short", "-j", key[-1]])
                start = perf_counter()
                payload = subprocess.check_output(
                    [*cmd, *map(str, files)], cwd=tmp, env=ordinary if is_python else isolated, timeout=1200
                )
                timing[key].append(perf_counter()-start)
                rows = json.loads(payload)
                if not is_python:
                    if rows["schema"] != "doparc.scan/1" or rows["synthetic"] or rows["input_count"] != len(files):
                        raise ValueError("unexpected native scan result")
                    rows = rows["windows"]
                if rows != seen.setdefault(key, rows):
                    raise ValueError("unstable output on a repeated scan")
                print(f"STEP {i+1}/{repeats} {key} {timing[key][-1]:.3f} s", flush=True)
            if seen["rust_1"] != seen["rust_4"] or seen["numpy_1"] != seen["numpy_4"]:
                raise ValueError("parallelism changed reports")
            print("STEP paired", difference(seen["numpy_1"], seen["rust_1"]), flush=True)
    save_once(out, dict(
        schema="doparc.scan-comparison/1", dataset="Pathak v2 • untrimmed WAV", files=len(files),
        scope="one invocation per batch, includes startup and decode, no HTML, flights or location",
        reference="NumPy screen_file, recover_short, 1 or 4 processes and ffprobe metadata",
        native="doparc scan --recover-short, FFmpeg only, no metadata probe",
        interpreter=platform.python_version(), parallel_reports_identical=True,
        recorded_s=timing, median_s={k: statistics.median(v) for k, v in timing.items()},
        comparison=difference(seen["numpy_1"], seen["rust_1"]),
    ))


def main():
    if sys.argv[1:2] == ["--reference"]:
        reference(sys.argv[3:], int(sys.argv[2]))
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--repeats", type=int, choices=range(1, 13), default=4)
    args = ap.parse_args()
    run(args.binary, args.inputs, args.out, args.repeats)


if __name__ == "__main__":
    main()
