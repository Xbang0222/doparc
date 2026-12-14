"""Rebuild the blind search with the exact original release bytes, independent of API availability."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dopgeo.archive import Asset, fetch, tag_for


def download(manifest, root, workers):
    root.mkdir(exist_ok=True, parents=True)
    records = json.loads(manifest.read_bytes())["files"]
    groups = {}
    jobs = []
    for row in sorted(records, key=lambda r: r["file"]):
        name = row["file"]
        tag = tag_for(name[1:11].replace(".", "-"), "prod")
        parts = groups.setdefault(tag, [])
        if name != tag + ".tar.a" + chr(97 + len(parts)):
            raise ValueError("航迹清单有重复、缺失或无效的分片")
        parts.append(name)
        url = f"https://github.com/adsblol/globe_history_2026/releases/download/{tag}/{name}"
        jobs.append(Asset(name, url, row["bytes"], "sha256:" + row["sha256"]))
    if len(groups) != 6 or any(len(p) != 2 for p in groups.values()):
        raise ValueError("首轮协议需要六个日期的全部十二份航迹分片")
    done = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed(pool.submit(fetch, job, root) for job in jobs):
            row = future.result()
            done[row["file"]] = row
            print(f"STEP 已验证 {len(done)}/{len(jobs)} 个分片", flush=True)
            tag = row["file"].split(".tar.")[0]
            if all(name in done for name in groups[tag]):
                target = root / (tag + ".json")
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps([done[n] for n in groups[tag]], indent=2))
                tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("results/us50/releases.json"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    download(args.manifest, args.out, args.workers)
