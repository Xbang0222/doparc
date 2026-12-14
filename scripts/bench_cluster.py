"""Measure fresh CPU staging, fan-out transfer, worker startup, scoring and verified merge.

All signal processing, archive indexing, staging and scoring are executed remotely.
The client forwards opaque chunks, manages leases and times the boundaries.
Requires a provisioned copy of the same release on every node.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .dispatch_colab import NAME, Batch, atomic, canonical, channels, parse
else:  # Also support direct execution on hosts that only copy these small scripts.
    from dispatch_colab import NAME, Batch, atomic, canonical, channels, parse


def ssh(node, cmd, key):
    argv = ["colab", "ssh", "-s", node, "-i", str(key), "--", cmd]
    result = subprocess.run(["timeout", "-k", "5", "360", *argv], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{node} 的远程阶段失败，退出码 {result.returncode}")
    return result.stdout


def run(a):
    with channels(a.monitor, [a.source, *a.nodes]):
        _run(a)


def _run(a):
    a.out.mkdir(exist_ok=False, parents=True)
    root = Path(__file__).parent
    start = last = time.monotonic()
    log = {}

    def stamp(stage):
        nonlocal last
        now = time.monotonic()
        log[stage] = now - last
        last = now
        print(f"STEP {stage} {log[stage]:.2f}s · 共 {now - start:.2f}s", flush=True)

    source = f"/content/{a.dataset}"
    name = "dg" + a.run
    path = f"/content/{name}"
    output = ssh(
        a.source,
        f"""set -e;cd /content/{a.source_release}
        mkdir {path};cp -r {source}/input {path}/input;ln -s {source}/days {path}/days
        export OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
        python -u -m experiments.field.window_index {path} >/content/transfer.log 2>&1
        cd {path};tar -cf ../{name}.tar compact input; cd /content
        split -b 40M -a 3 {name}.tar {name}.part-
        echo STAGED $(sha256sum {name}.tar | cut -d' ' -f1) $(ls {name}.part-*|tail -1) $(stat -c %s {name}.tar)""",
        a.key,
    )
    m = re.search(r"^STAGED ([0-9a-f]{64}) [a-zA-Z0-9-]+\.part-aa([a-z]) ([0-9]+)$", output, re.M)
    if not m:
        raise ValueError("封装未返回有序分片清单")
    checksum, suffix, total = m.groups()
    stamp("stage")
    subprocess.run(
        ["bash", str(root / "shuttle_colab.sh"), a.source, str(a.out / "relay"), name, suffix, *a.nodes], check=True
    )
    stamp("relay")

    def unpack(node):
        result = ssh(
            node,
            f"""set -e; cd /content; mkdir {path};cat {name}.part-aa? > {name}.tar
            echo '{checksum}  {name}.tar' | sha256sum -c -; tar -xf {name}.tar -C {path}; echo VERIFIED""",
            a.key,
        )
        if "VERIFIED" not in result:
            raise ValueError("传输后的数据校验失败")

    with ThreadPoolExecutor(max_workers=len(a.nodes)) as pool:
        list(pool.map(unpack, a.nodes))
    stamp("unpack")
    cmd = [
        name,
        str(a.out / "predictions"),
        *a.nodes,
        "--require-gpu",
        "--release",
        a.release,
        "--key",
        str(a.key),
        "--run",
        a.run,
        "--last",
        str(a.last),
        "--lanes",
        str(a.lanes),
    ]
    if a.monitor:
        cmd.extend(["--monitor", str(a.monitor)])
    Batch(parse(cmd)).run(reserved=True)
    stamp("dispatch")
    predictions = a.out / "predictions"
    timing = json.loads((predictions / "timing.json").read_bytes())
    if timing["done"] != 2 * a.last or any(not r["complete"] for r in timing["nodes"].values()):
        raise ValueError("并非所有参与节点均完成任务，不能充当有效性能基准")
    if a.reference:
        if (predictions / "signatures.json").read_bytes() != a.reference.read_bytes():
            raise ValueError("重放结果与基线不符")
    stamp("verify")
    doc = dict(
        elapsed_s=last - start,
        stages_s=log,
        nodes=timing["nodes"],
        jobs=timing["done"],
        run=a.run,
        bytes_per_copy=int(total),
        payload_sha256=checksum,
        reference_equal=bool(a.reference),
        input_state="Selected 30 s waveforms, daily US50 indices, cached terrain, live runtimes",
        endpoint="All ordered result digests verified and merged on controller",
    )
    atomic(a.out / "end-to-end.json", canonical(doc))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("out", type=Path)
    p.add_argument("nodes", nargs="+")
    p.add_argument("--run", required=True)
    p.add_argument("--release", required=True)
    p.add_argument("--source-release", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--monitor", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--key", type=Path, default=Path.home() / ".ssh/colab_ed25519")
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--lanes", type=int, default=1, choices=range(1, 9))
    args = p.parse_args()
    if (
        not all(NAME.fullmatch(n) for n in (args.source, args.source_release, args.release, args.dataset, *args.nodes))
        or args.source in args.nodes
        or len(set(args.nodes)) != len(args.nodes)
        or args.last < 1
        or not re.fullmatch("[A-Za-z0-9-]{1,32}", args.run)
    ):
        p.error("批次参数无效")
    run(args)
