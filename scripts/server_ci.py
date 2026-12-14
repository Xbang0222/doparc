"""Run the locked CPU matrix on a research server. No hosted runner, credentials or push hooks."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from dopgeo import __version__
from dopgeo.provenance import MANIFEST, revision, verified_inventory

from .source import export, source_paths

VERSIONS = ("3.10", "3.11", "3.12", "3.13")
ROOT = Path(__file__).resolve().parents[1]


def snapshot(root: Path, dest: Path, sha: str):
    """Each interpreter gets a private working tree with the same validated inputs."""
    if (root / ".git").exists():
        source = export(root, dest, source_paths(root), __version__)
        with ZipFile(source) as archive:
            archive.extractall(dest)
        tree = dest / f"dopgeo-{__version__}"
    else:
        tree = root
    if verified_inventory(tree)[0] != sha:
        raise ValueError("源码准备期间版本发生变化")
    return tree


def totals(log: str):
    counts = dict.fromkeys(("passed", "skipped", "deselected", "failed", "error"), 0)
    for value, key in re.findall(r"\b(\d+) (passed|skipped|deselected|failed|error)s?\b", log):
        counts[key] = int(value)
    return counts


def run_one(version, tree, paths, work, output):
    start = time.monotonic()
    path = output / f"python-{version}.log"
    checkout = work / f"python-{version}"
    checkout.mkdir()
    for rel in [*paths, Path(MANIFEST)]:
        (checkout / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree / rel, checkout / rel)
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(checkout / ".mpl"),
               DOPGEO_BACKEND="cpu", DOPGEO_NATIVE="off", UV_LINK_MODE="copy")
    for name in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV", "DOPGEO_GIT_REV", "PYTHONPATH", "PYTEST_ADDOPTS"):
        env.pop(name, None)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    python = ".venv/bin/python"
    test = [python, "-m", "pytest", "-q", "-m", "not gpu and not network"]
    if version == "3.12":
        test += ["--cov=dopgeo", "--cov-report=term"]
    commands = [
        ["uv", "sync", "--locked", "--python", version, "--extra", "fast", "--extra", "dev",
         "--extra", "browser", "--extra", "research"],
        [python, "-m", "scripts.check_tree"],
        [".venv/bin/dopgeo", "doctor", "--require", "web"],
        test,
    ]
    print(f"START Python {version}", flush=True)
    with path.open("w") as log:
        for cmd in commands:
            result = subprocess.run(cmd, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                break
    counts = totals(path.read_text(errors="replace"))
    ok = not result.returncode and counts["passed"] > 0 and not counts["failed"] and not counts["error"]
    seconds = round(time.monotonic() - start, 2)
    print(f"{'PASS' if ok else 'FAIL'} Python {version} · {seconds}s · {path.name}", flush=True)
    return {"python": version, "ok": ok, "seconds": seconds, "tests": counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--versions", nargs="+", choices=VERSIONS, default=VERSIONS)
    p.add_argument("--jobs", type=int, default=min(4, max(1, (os.cpu_count() or 1) // 2)))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.jobs < 1 or len(set(args.versions)) != len(args.versions):
        p.error("--jobs 应大于零，版本不得重复")
    sha = revision(ROOT)
    now = datetime.now(timezone.utc)
    output = args.out or ROOT / "artifacts" / "ci" / f"{sha[:12]}-{now:%Y%m%dT%H%M%SZ}"
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="doparc-ci-") as tmp:
        work = Path(tmp)
        tree = snapshot(ROOT, work, sha)
        _, paths = verified_inventory(tree)
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(args.versions))) as pool:
            tasks = [pool.submit(run_one, v, tree, paths, work, output) for v in args.versions]
            matrix = [f.result() for f in tasks]
    result = {"schema": "doparc.ci/1", "revision": sha, "started_utc": now.isoformat(), "cpu": matrix}
    report = output / "validation.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(report)
    if not all(row["ok"] for row in matrix):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
