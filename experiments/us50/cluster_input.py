"""Adapt the blind US50 waveforms to the time-window index, without any answer files."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def prepare(source: Path, destination: Path):
    if destination.exists():
        raise FileExistsError("请使用新的输入目录")
    pairs = json.loads((source / "queries.json").read_bytes())
    if len(pairs) != 20 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("需要 20 对完整的 US50 录音")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as folder:
        temp = Path(folder)
        output = []
        for i, pair in enumerate(pairs):
            entries = []
            for j, entry in enumerate(pair):
                name = f"event_{2 * i + j + 1:02}"
                epoch = entry["epoch"]
                if entry["name"] != name or not np.isfinite(epoch):
                    raise ValueError("文件顺序或 UTC 时间无效")
                file = source / (name + ".npz")
                with np.load(file, allow_pickle=False) as data:
                    if set(data.files) != {"x", "sr"}:
                        raise ValueError("波形容器含额外信息")
                    audio, sr = data["x"], int(data["sr"])
                if audio.ndim != 1 or sr < 6000 or len(audio) < 10 * sr or not np.isfinite(audio).all():
                    raise ValueError("输入波形或采样率无效")
                entries.append(dict(name=name, epoch=epoch, duration_s=len(audio) / sr))
                shutil.copyfile(file, temp / file.name)
            output.append(entries)
        (temp / "queries.json").write_text(json.dumps(output, indent=2, allow_nan=False))
        temp.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    prepare(args.source, args.destination)
