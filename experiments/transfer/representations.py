"""固定五秒窗。只生成片段特征，独立判分另见 transfer_eval。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from dopgeo.screening import LENGTH, SECONDS, SR, features
from experiments.transfer.aero_fetch import DIGESTS, md5
from experiments.transfer.esc50 import META, ROOT

YAMNET = {
    "saved_model.pb": "672af6e1e34fe15a42d45d70217fd39f97e10aef9b0effbf9b0bf7826fccd462",
    "variables/variables.data-00000-of-00001": "d6753f22f173b2a8b1ce78918eaae79bf0a41ca61f4cfe9a1b948c97ff094ddc",
    "variables/variables.index": "0bc2ca10e56e8a71b96a2cad26adbbabff927e9344fbd2df8ae7275ddf76ae1e",
}
PACK = 12
STRIDE = 7680
FRAMES = 10


def checked_yamnet(path):
    for filename, digest in YAMNET.items():
        if hashlib.sha256((path / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("YAMNet 文件不符合固定版本")
    import tensorflow as tf

    # GPU 上禁用 TF32，以便同批和单窗的 FP32 推理可逐帧交叉验证。
    tf.config.experimental.enable_tensor_float_32_execution(False)
    model = tf.saved_model.load(str(path))
    return model


def embedding(model, raw, *, verify=False):
    """模型帧间隔 0.48 秒，最后一帧于 4.32 秒起，含 STFT 后不到 5.30 秒。"""
    count = len(raw)
    if raw.shape != (count, LENGTH) or count < 1 or not np.isfinite(raw).all():
        raise ValueError("五秒窗无效")
    native = np.clip(resample_poly(raw.astype(np.float32), 2, 1, axis=1), -1.0, 1.0)
    block = np.zeros((count, PACK * STRIDE), dtype=np.float32)
    block[:, : 2 * LENGTH] = native
    _, vectors, _ = model(block.ravel())
    offsets = PACK * np.arange(count)[:, None] + np.arange(FRAMES)[None, :]
    grouped = vectors.numpy()[offsets]
    if grouped.shape != (count, FRAMES, 1024) or not np.isfinite(grouped).all():
        raise ValueError("模型帧数或维度异常")
    if verify:
        for i in sorted({0, count // 2, count - 1}):
            expected = model(native[i])[1].numpy()
            np.testing.assert_allclose(grouped[i], expected, atol=1e-4, rtol=1e-4)
        print("STEP 独立封窗校验通过", count, vectors.device, flush=True)
    return grouped.mean(axis=1)


@lru_cache(maxsize=2)
def archive(path):
    return ZipFile(path)


def resample(x, rate):
    if x.shape != (rate * SECONDS,) or not np.isfinite(x).all():
        raise ValueError("必须提供单声道五秒片段")
    divisor = math.gcd(SR, rate)
    return resample_poly(x, SR // divisor, rate // divisor)


def load_clip(job):
    kind, src, member, offset, duration, centre = job
    if kind == "phone":
        with np.load(src / member, allow_pickle=False) as z:
            x = z["x"]
            if int(z["sr"]) != SR or x.ndim != 1 or len(x) < LENGTH:
                raise ValueError("手机录音格式有误")
        waves = x[: len(x) // LENGTH * LENGTH].reshape(-1, LENGTH)
    else:
        x, rate = sf.read(io.BytesIO(archive(src).read(member)), dtype="float32")
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("需要单声道")
        if kind == "fsd" and len(x) < rate * SECONDS:
            return None
        end = len(x) / rate if duration is None else min(offset + duration, len(x) / rate)
        if kind == "esc" and (rate != 44100 or len(x) != rate * SECONDS):
            raise ValueError("ESC-50 格式不符")
        if end - offset < SECONDS:
            raise ValueError("短片段")
        times = (
            [(offset + end - SECONDS) / 2] if centre else offset + np.arange(int((end - offset) // SECONDS)) * SECONDS
        )
        starts = [round(t * rate) for t in times]
        waves = np.stack([resample(x[t : t + rate * SECONDS], rate) for t in starts])
    return np.stack([features(x)[0] for x in waves]), waves.astype(np.float32)


def esc(folder):
    src = folder / "esc-v1.zip"
    with ZipFile(src) as z:
        meta = z.read(ROOT + "/meta/esc50.csv")
        if hashlib.sha256(meta).hexdigest() != META:
            raise ValueError("ESC-50 元数据已改变")
        rows = sorted(csv.DictReader(io.StringIO(meta.decode())), key=lambda r: r["filename"])
    if len(rows) != 2000:
        raise ValueError("ESC-50 不完整")
    jobs = [("esc", src, ROOT + "/audio/" + r["filename"], 0, None, True) for r in rows]
    return jobs, dict(
        source=[int(r["src_file"]) for r in rows],
        fold=[int(r["fold"]) for r in rows],
        label=[r["category"] for r in rows],
    )


def phone(folder, expected):
    files = sorted(p.name for p in folder.glob("event_*.npz"))
    # US50 的 prepare 用两位编号，跨来源打包和近飞窗口用三位。
    # 整批只允许一种命名，不能混用、漏项或重放同一编号。
    widths = (2, 3) if expected == 40 else (3,)
    if not any(files == [f"event_{k:0{width}d}.npz" for k in range(1, expected + 1)] for width in widths):
        raise ValueError("录音清单不匹配")
    return [("phone", folder, s, 0, None, False) for s in files], dict()


def australia(folder, stream=False):
    names = ("env_audio.zip", "environment_class_mappings.csv") if stream else ("audio.zip", "sample_meta.csv")
    if any(md5(folder / n) != DIGESTS[n] for n in names):
        raise ValueError("澳洲文件不完整")
    import pandas as pd

    src = folder / names[0]
    if stream:
        df = pd.read_csv(folder / names[1], dtype=str)
        if df.shape != (720, 6) or list(df.columns) != list("012345"):
            raise ValueError("每小时标签不完整")
        y = df.replace({"ignore": "-1"}).astype(int).to_numpy().T.ravel()
        return [("stream", src, f"env_audio/{k + 1}_AUDIO.wav", 0, None, False) for k in range(6)], dict(label=y)
    df = pd.read_csv(folder / names[1])
    train = df["train-test"] == "train"
    if (
        train.sum() != 1479
        or (df["train-test"] == "test").sum() != 416
        or set(df.session[train]) & set(df.session[~train])
    ):
        raise ValueError("未遵守发布方划分")
    with ZipFile(src) as z:
        locations = {Path(s).name: s for s in z.namelist() if s.lower().endswith(".wav")}
    jobs = [
        ("au", src, locations[row["filename"]], row["offset"], row["duration"], row["train-test"] == "test")
        for row in df.to_dict("records")
    ]
    return jobs, dict(train=train.to_numpy(), label=df["class"].to_numpy(dtype=int))


def extract(kind, folder, model_path, out, workers, batch):
    if kind in ("fsd", "fresh"):
        from experiments.transfer.fsd import evaluation

        jobs, fields = evaluation(folder, dev=kind == "fresh")
    elif kind in ("phone", "cue"):
        jobs, fields = phone(folder, 40 if kind == "phone" else 32)
    elif kind == "esc":
        jobs, fields = esc(folder)
    else:
        jobs, fields = australia(folder, stream=kind == "stream")
    print(f"STEP 跨来源特征 · {kind} · 0/{len(jobs)}", flush=True)
    state = defaultdict(list)
    model = checked_yamnet(model_path)
    buffered = []

    def flush():
        if not buffered:
            return
        vectors = embedding(model, np.stack(buffered), verify=not state["deep"])
        state["deep"].append(vectors)
        buffered.clear()

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, value in enumerate(pool.map(load_clip, jobs, chunksize=6 if len(jobs) > 100 else 1), 1):
            if value is None:
                state["count"].append(0)
            else:
                base, clips = value
                if kind == "stream" and len(base) != 720:
                    raise ValueError("连续录音长度错误")
                state["count"].append(len(base))
                state["spectrum"].append(base)
                for x in clips:
                    buffered.append(x)
                    if len(buffered) == batch:
                        flush()
            if i % 200 == 0 or i == len(jobs) or kind == "stream":
                print(f"STEP 跨来源特征 · {kind} · {i}/{len(jobs)}", flush=True)
        flush()
    spectrum = np.concatenate(state["spectrum"])
    deep = np.concatenate(state["deep"])
    lengths = np.array(state["count"])
    if len(deep) != len(spectrum) or len(deep) != lengths.sum():
        raise ValueError("五秒窗对应错误")
    out.parent.mkdir(exist_ok=True, parents=True)
    data = dict(spectrum=spectrum, deep=deep, count=lengths, kind=kind, yamnet=YAMNET["saved_model.pb"], **fields)
    if out.exists():
        with np.load(out, allow_pickle=False) as z:
            if set(data) != set(z.files) or not all(np.array_equal(z[k], v) for k, v in data.items()):
                raise ValueError("特征变化，拒绝覆写")
    else:
        tmp = out.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, **data)
        tmp.replace(out)
    print("STEP 特征就绪", kind, len(spectrum), hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("esc", "phone", "au", "stream", "fsd", "cue", "fresh"))
    p.add_argument("input", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    extract(a.kind, a.input, a.model, a.output, a.workers, a.batch)
