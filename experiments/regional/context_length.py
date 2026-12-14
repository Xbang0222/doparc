"""Expand the already selected audio without moving to another file or ranking it again."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from dopgeo.audio import load_audio
from experiments.regional.arctic import CREDIT, SR, read, unlock
from experiments.regional.common import prepare, sha256

SECONDS = 90


def expand_bounds(samples, offset, sr=SR):
    """Centre on the original 30-second selection, then clamp to WAV bounds."""
    if samples < SECONDS * sr or not 0 <= offset <= samples - 30 * sr:
        raise ValueError("无法扩展原始片段")
    return max(0, min(offset - (SECONDS - 30) * sr // 2, samples - SECONDS * sr))


def build(original, root):
    source = read(original / "source.json")
    checks = read(original / "original-sha256.json")
    if source["extra"]["waves"] != sha256(original / "original-sha256.json") or source["inputs_sha256"] != sha256(
        original / "input/queries.json"
    ):
        raise ValueError("原始录音或清单不一致")
    queries = read(original / "input/queries.json")
    items = read(original / "original-entries.json")
    lookup = {checks[e["id"]]: e for e in items}
    if len(lookup) != len(items) or len(items) != 188 or len(queries) != 140:
        raise ValueError("完整的原始清单缺失或重复")

    def expand(entry, meta):
        e = lookup[meta["original_sha256"]]
        path = original / "clips" / (e["id"] + ".wav")
        if sha256(path) != meta["original_sha256"] or entry["name"] != meta["name"]:
            raise ValueError("原始录音或窗口发生变化")
        x, sr = load_audio(str(path))
        start = meta["start"]
        if sr != SR or abs(entry["epoch"] - e["epoch"] - start / sr) > 1e-6:
            raise ValueError("采样时钟不一致")
        if hashlib.sha256(x[start : start + 30 * sr].tobytes()).hexdigest() != meta["waveform_sha256"]:
            raise ValueError("原始 30 秒片段不一致")
        off = expand_bounds(len(x), start, sr)
        data = x[off : off + SECONDS * sr]
        info = dict(
            start=off,
            detected=meta["detected"],
            window_in_parent=meta["name"],
            selected_start_in_expansion=start - off,
            original_sha256=meta["original_sha256"],
            waveform_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
        )
        return "fixed", e["epoch"] + off / sr, data, info

    pairs = []
    # Never consult the parent's predictions or reference, nor omit a missed case.
    for i in (*range(11, 22), *range(81, 140)):
        pairs.append([expand(e, m) for e, m in zip(queries[i], source["windows"][i], strict=True)])
        if len(pairs) % 10 == 0:
            print(f"STEP 扩展相同窗口 · {len(pairs)}/70", flush=True)
    prepare(
        root,
        pairs,
        credits=CREDIT,
        defer_reference=True,
        seconds=SECONDS,
        extra=dict(
            parent_sha256=sha256(original / "source.json"),
            selected_seconds=30,
            duration=SECONDS,
            repeated=True,
            screening="Inherited from the 30-second window",
            assisted="Uses proximity to select original window, not blind.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "unlock"))
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        build(args.source, args.root)
    else:
        unlock(args.source, args.root, name="arctic90")
