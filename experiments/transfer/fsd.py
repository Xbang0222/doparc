"""FSD50K 官方评估与分离的追加校准。重叠来源、许可和有效时长分别留数。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from experiments.transfer.aero_fetch import download, md5
from experiments.transfer.esc50 import META, REVISION

BASE = "https://zenodo.org/records/4060432/files/"
DIGESTS = {
    "FSD50K.eval_audio.z01": "3090670eaeecc013ca1ff84fe4442aeb",
    "FSD50K.eval_audio.zip": "6fa47636c3a3ad5c7dfeba99f2637982",
    "FSD50K.metadata.zip": "b9ea0c829a411c1d42adb9da539ed237",
    "FSD50K.ground_truth.zip": "ca27382c195e37d2269c4c866dd73485",
}
DEVELOPMENT = {
    "FSD50K.dev_audio.z01": "faa7cf4cc076fc34a44a479a5ed862a3",
    "FSD50K.dev_audio.z02": "8f9b66153e68571164fb1315d00bc7bc",
    "FSD50K.dev_audio.z03": "1196ef47d267a993d30fa98af54b7159",
    "FSD50K.dev_audio.z04": "d088ac4e11ba53daf9f7574c11cccac9",
    "FSD50K.dev_audio.z05": "81356521aa159accd3c35de22da28c7f",
    "FSD50K.dev_audio.zip": "c480d119b8f7a7e32fdb58f3ea4d6c5a",
    **{k: v for k, v in DIGESTS.items() if "eval_audio" not in k},
}
ALLOWED = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0",
    "http://creativecommons.org/licenses/by/3.0/": "CC BY 3.0",
    "http://creativecommons.org/licenses/by-nc/3.0/": "CC BY-NC 3.0",
}


def fetch(root, workers, *, dev=False):
    checksums = DEVELOPMENT if dev else DIGESTS
    merged = "dev-full.zip" if dev else "complete.zip"
    archive = "FSD50K.dev_audio.zip" if dev else "FSD50K.eval_audio.zip"
    if not 1 <= workers <= 8:
        raise ValueError("下载并发数超出范围")
    root.mkdir(exist_ok=True, parents=True)
    esc = root / "esc/esc50.csv"
    if not esc.is_file():
        esc.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(
            f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{REVISION}/meta/esc50.csv", timeout=45
        ) as r:
            body = r.read()
        if hashlib.sha256(body).hexdigest() != META:
            raise ValueError("ESC-50 目录摘要变化")
        esc.write_bytes(body)

    def part(name):
        download(root, name, workers, base=BASE, digests=checksums, label="外部录音")

    with ThreadPoolExecutor(max_workers=min(len(checksums), max(1, 12 // workers))) as pool:
        list(pool.map(part, checksums))
    if not (root / merged).exists():
        tmp = root / ("partial-" + merged)
        tmp.unlink(missing_ok=True)
        subprocess.run(["zip", "-q", "-s", "0", archive, "--out", tmp.name], cwd=root, check=True)
        tmp.replace(root / merged)
    print("STEP FSD50K 分卷校验解包完成", merged, flush=True)


def filter_sources(rows, info, overlap):
    selected = []
    counts = Counter()
    ids = set()
    for row in rows:
        key = row["fname"]
        if not key.isascii() or not key.isdecimal() or key in ids:
            raise ValueError("音频编号重复或不安全")
        ids.add(key)
        if key in overlap:
            counts["overlap"] += 1
            continue
        lic = info[key]["license"]
        if lic not in ALLOWED:
            counts["license"] += 1
            continue
        labels = set(row["labels"].split(","))
        fixed = "Fixed-wing_aircraft_and_airplane" in labels
        aircraft = fixed or "Aircraft" in labels
        selected.append((key, int(aircraft) + int(fixed), ALLOWED[lic]))
    return selected, counts


def contributor_check(selected, info, previous):
    def person(v):
        return (v.get("uploader") or "").strip().lower()

    older = {person(v) for v in previous.values()} - {""}
    kept = []
    groups = {}
    counts = Counter()
    for k, label, license_name in selected:
        name = person(info[k])
        if k in previous or name in older:
            counts["previous"] += 1
            continue
        if not name:
            counts["missing"] += 1
            continue
        hashed = hashlib.sha256(("dopgeo-v1/" + name).encode("utf-8")).digest()
        split = int.from_bytes(hashed[:8], "big") % 5 < 2
        code = groups.setdefault(name, len(groups))
        kept.append((k, label, license_name, split, code))
    return kept, counts


def evaluation(root, *, dev=False):
    checksums = DEVELOPMENT if dev else DIGESTS
    split = "dev" if dev else "eval"
    if any(md5(root / k) != digest for k, digest in checksums.items()):
        raise ValueError("FSD50K 文件不完整")
    esc = (root / "esc/esc50.csv").read_bytes()
    if hashlib.sha256(esc).hexdigest() != META:
        raise ValueError("需冻结的 ESC-50 目录")
    overlap = {r["src_file"] for r in csv.DictReader(io.StringIO(esc.decode()))}
    with ZipFile(root / "FSD50K.ground_truth.zip") as z:
        rows = list(csv.DictReader(io.StringIO(z.read(f"FSD50K.ground_truth/{split}.csv").decode())))
    with ZipFile(root / "FSD50K.metadata.zip") as z:
        info = json.loads(z.read(f"FSD50K.metadata/{split}_clips_info_FSD50K.json"))
        if dev:
            previous = json.loads(z.read("FSD50K.metadata/eval_clips_info_FSD50K.json"))
    selected, counts = filter_sources(rows, info, overlap)
    if (
        len(rows) != (40966 if dev else 10231)
        or (not dev and counts["overlap"] != 152)
        or sum(counts.values()) + len(selected) != len(rows)
    ):
        raise ValueError("评估划分与预检不符")
    extra = {}
    if dev:
        keep, drop = contributor_check(selected, info, previous)
        extra = dict(
            previous=drop["previous"],
            missing=drop["missing"],
            calibration=[r[3] for r in keep],
            group=[r[4] for r in keep],
        )
        selected = [r[:3] for r in keep]
    folder = root / ("dev-full.zip" if dev else "complete.zip")
    with ZipFile(folder) as z:
        files = [name for name in z.namelist() if name.endswith(".wav")]
    if sorted(files) != sorted(f"FSD50K.{split}_audio/" + r["fname"] + ".wav" for r in rows):
        raise ValueError("解包后录音缺失或重复")
    jobs = [("fsd", folder, f"FSD50K.{split}_audio/" + k + ".wav", 0, None, True) for k, _, _ in selected]
    # 只将来源摘要、类别和许可留在判分特征包，不将名称或文字送进分类器。
    fingerprint = hashlib.sha256("\n".join(k for k, _, _ in selected).encode()).hexdigest()
    return jobs, dict(
        label=[v for _, v, _ in selected],
        license=[s for _, _, s in selected],
        overlap=counts["overlap"],
        restricted=counts["license"],
        pool=len(rows),
        selection=fingerprint,
        **extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4, help="每卷同时读取的分片数")
    p.add_argument("--dev", action="store_true", help="只取追加的开发划分")
    a = p.parse_args()
    fetch(a.root, a.workers, dev=a.dev)
