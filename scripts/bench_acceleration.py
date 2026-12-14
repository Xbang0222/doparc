"""同机比较两个 checkout 的单事件流程和速度–斜距拟合。每次运行一个版本，隔离导入与 CUDA。"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.io.wavfile import write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=["cpu", "gpu"], required=True)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    root = args.checkout.resolve()
    sys.path[:0] = [str(root / "src"), str(Path(__file__).resolve().parents[1] / "tests")]
    os.environ["DOPGEO_BACKEND"] = args.backend
    import synth
    from dopgeo import backend, doppler, pipeline
    from test_pipeline import _write_scene

    be = backend.resolve(args.backend)
    report = {"backend": be.to_dict(), "numpy": np.__version__, "timings": []}
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        wd = Path(temp)
        text, traces = _write_scene(wd, 1, sigma=0.2)
        tr = traces[0]
        t = np.arange(200 * 8000) / 8000
        tone = np.sin(np.cumsum(np.interp(t, tr.t, tr.f_true) * (2 * np.pi / 8000)))
        write(wd / "tone.wav", 8000, tone.astype("float32"))
        text = text.replace("unused.wav", str(wd / "tone.wav")).replace("grid_m = 200", "grid_m = 50")
        text = text.replace("dt_max = 3.0", "dt_max = 10.0").replace("workers = 1", "workers = 4")
        text += f'\n[time]\nrecording_start_utc = "{synth.iso_utc(synth.REC_START)}"\ntol_s = 10\n'
        (wd / "case.toml").write_text(text)
        for i in range(args.repeat + 1):
            print(f"STEP {args.backend} {'预热' if not i else str(i) + '/' + str(args.repeat)}", flush=True)
            start = perf_counter()
            kw = {"backend": be} if be.is_gpu else {}
            profile = doppler.vd_profile(tr.t, tr.f, t_cpa=tr.t_cpa, **kw)
            mid = perf_counter()
            result = pipeline.run_single_search(str(wd / "case.toml"), log=lambda *a: None)
            stop = perf_counter()
            report["timings"].append(dict(warmup=i == 0, profile_s=mid-start, single_s=stop-mid,
                                           total_s=stop-start))
        df = pd.read_parquet(wd / "out/candidates.parquet").sort_values(["icao", "lat", "lon"])
        report["candidates"] = len(df)
        report["winner"] = {k: result[k] for k in ("best_lat", "best_lon", "icao", "value")}
        arrays = {key: df[key].to_numpy() for key in ("lat", "lon", "rms", "delta", "bright")}
        arrays.update(profile=profile["rms"], frequency=profile["f0"])
        np.savez(args.out / "scores.npz", **arrays)
        if args.reference:
            with np.load(args.reference / "scores.npz") as ref:
                report["max_abs_diff"] = {k: float(np.max(np.abs(a - ref[k]))) for k, a in arrays.items()}
                for k, a in arrays.items():
                    tol = 1e-5 if k == "bright" else 1e-8 if k in ("rms", "frequency", "profile") else 0
                    np.testing.assert_allclose(a, ref[k], atol=tol, rtol=0, err_msg=k)
            baseline = json.loads((args.reference / "time.json").read_text())["winner"]
            assert all(report["winner"][k] == baseline[k] for k in ("best_lat", "best_lon", "icao"))
    report["median_s"] = {k: float(np.median([row[k] for row in report["timings"][1:]]))
                          for k in ("profile_s", "single_s", "total_s")}
    (args.out / "time.json").write_text(json.dumps(report, indent=2))
    print(f"STEP {args.backend} 完成 · {len(df)} 个候选点", flush=True)


if __name__ == "__main__":
    main()
