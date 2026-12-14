"""两端频率复核实验。控制条件和阈值见 PROPELLER.md。"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dopgeo.geo import haversine_m
from dopgeo.retrieval.endpoints import TOLERANCES, additional_support, inspect
from dopgeo.retrieval.profiles import profile, waveform_frames
from dopgeo.retrieval.search import prepare_grid, retrieve
from dopgeo.retrieval.terrain import Terrain
from experiments.regional.common import save_once, sha256
from experiments.regional.paired import SR, N, observations
from experiments.regional.park_injection import CFG, CLOCKS, read
from experiments.regional.path_replay import COUNT, digest
from experiments.us50.predict import freeze, load_inputs
from experiments.us50.score import scan

LABELS = ("original", "knots", "dense", "phase", "minus5", "minus15", "mix", "drift")
MODEL = "carrier-fine"


def check(pred, banks, frames, waves, terrain, plan):
    info = inspect(pred, banks, frames, waves, terrain, CFG, plan)
    return dict(
        accepted=pred["status"] == "candidate",
        after={str(t): additional_support(pred, info, CFG.min_events, t) for t in TOLERANCES},
        both=[None if not v else v["2"]["hits"] for v in info],
        supported=sum(c["supported"] for c in pred["checks"]),
        ids=[c["track"] for c in pred["checks"]],
        top=pred["ranked"][:1],
    )


def signature(source, site, clock):
    return dict(
        packet=sha256(source / "packet/manifest.json"),
        program=sha256(Path(__file__)),
        check=sha256(Path(inspect.__code__.co_filename)),
        site=site,
        clock=clock,
    )


def waves_for(q, entry, root, prior, path, first):
    if not entry:
        with np.load(root / "input" / (q["name"] + ".npz"), allow_pickle=False) as z:
            return dict(original=z["x"])
    rows = observations(root, prior / "packet", first, q)
    rows["knots"] = rows.pop("clean")
    src = path / "packet" / (q["name"] + ".npz")
    if sha256(src) != entry["wave"] or digest(rows["knots"]) != entry["prior"]:
        raise ValueError("模拟波形已改变")
    with np.load(src, allow_pickle=False) as z:
        rows["dense"] = z["dense"]
    return rows


def replay(a):
    from scripts.rank_worker import Runtime

    if not 0 <= a.part < a.parts:
        raise ValueError("分片信息无效")
    runtime = Runtime(a.root, a.terrain, "v1", "gpu", 2)
    plan = profile(MODEL)
    path = a.path
    manifest = read(path / "packet/manifest.json")
    first = read(a.prior / "packet/manifest.json")
    if (
        len(manifest["entries"]) != 2 * N
        or manifest["queries"] != sha256(a.root / "input/queries.json")
        or manifest["previous"] != sha256(a.prior / "packet/manifest.json")
        or not runtime.continuous
    ):
        raise ValueError("输入摘要校验失败")
    dest = a.out / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(1, COUNT + 1):
        clocks = [v for j, v in enumerate(CLOCKS) if (2 * i - 2 + j) % a.parts == a.part]
        if not clocks:
            continue
        query = runtime.queries[i - 1]
        signals = [waves_for(q, manifest["entries"].get(q["name"]), a.root, a.prior, path, first) for q in query]
        if set(signals[0]) != set(signals[1]):
            raise ValueError("两段可用信号不一致")
        labels = LABELS if len(signals[0]) > 1 else LABELS[:1]
        frames = {
            w: [waveform_frames(MODEL, q["name"], signal[w], SR, CFG) for signal, q in zip(signals, query, strict=True)]
            for w in labels
        }
        for clock in clocks:
            name = f"{i:02}-{clock}.json"
            target = dest / name
            sig = signature(a.path, i, clock)
            if target.exists():
                if read(target)["signature"] != sig:
                    raise ValueError("断点的内容摘要不同")
                continue
            banks, _ = runtime.load(i, clock)
            g = prepare_grid(banks, frames["original"], runtime.terrain, CFG, plan, backend=runtime.backend)
            old = read(path / "predictions" / name)["results"]
            results = {}
            for w, inputs in frames.items():
                p = retrieve(
                    banks,
                    inputs,
                    runtime.terrain,
                    runtime.fine,
                    cfg=CFG,
                    plan=plan,
                    backend=runtime.backend,
                    prepared=g,
                )
                item = check(p, banks, inputs, [(x[w], SR) for x in signals], runtime.fine, plan)
                if w in ("knots", "dense", "original"):
                    parent = old[MODEL + "/" + w]
                    if any(item[k] != parent[k] for k in ("ids", "accepted", "top", "supported")):
                        raise ValueError("不能重放原始排名与核验")
                results[w] = item
            freeze(target, dict(signature=sig, results=results))
            print(f"STEP 终点复核 · {len(list(dest.glob('*.json')))}/32 · {len(results)} 项", flush=True)
            del g


def seal(a):
    rows = {}
    manifest = read(a.path / "packet/manifest.json")
    for i in range(1, COUNT + 1):
        labels = LABELS if f"event_{2 * i:03}" in manifest["entries"] else LABELS[:1]
        for c in CLOCKS:
            file = a.out / "predictions" / f"{i:02}-{c}.json"
            d = read(file)
            if signature(a.path, i, c) != d["signature"] or set(labels) != set(d["results"]):
                raise ValueError("缺少完整对照")
            rows[file.name] = sha256(file)
    save_once(a.out / "checksums.json", rows)


def phone(a):
    inputs = a.root / "blinded/utc"
    queries = read(inputs / "queries.json")
    out = a.out
    terrain = Terrain(str(a.terrain), 10)
    for m, folder in (("v1", "frozen"), (MODEL, "check-" + MODEL)):
        directory = a.root / folder
        signatures = scan(directory, paired_only=True)
        sealed = read(directory / "sha256.json")
        if not all(sealed.get(k) == v for k, v in signatures.items()):
            raise ValueError("手机排名未完全封存")
        plan = profile(m)
        results = {}
        for c in CLOCKS:
            cases = []
            args = SimpleNamespace(inputs=inputs, banks=a.root / "banks", mode=c, profile=m)
            for i, q in enumerate(queries, 1):
                file = directory / c / f"{i:02}.json"
                p = read(file)["prediction"]
                banks, frames = load_inputs(q, args, CFG)
                waves = []
                for v in q:
                    with np.load(inputs / (v["name"] + ".npz"), allow_pickle=False) as z:
                        waves.append((z["x"], int(z["sr"])))
                item = check(p, banks, frames, waves, terrain, plan)
                cases.append(dict(pair=i, accepted=item["accepted"], after=item["after"]))
            results[c] = cases
            print("STEP 手机端点复核", m, c, len(cases), flush=True)
        save_once(out / (m + ".json"), dict(seal=sha256(directory / "sha256.json"), results=results))


def totals(rows):
    """未标注时仅检查距离。错时和打乱相位必须拒答。"""
    table = {}
    for key in ("legacy", *[str(t) for t in TOLERANCES]):
        accepted = [r for r in rows if r["acceptance"][key]]
        table[key] = dict(
            accepted=len(accepted),
            correct=sum(x["correct"] for x in accepted),
            wrong=sum(not x["correct"] for x in accepted),
        )
    return dict(n=len(rows), hit=sum(x["correct"] for x in rows), gates=table)


def row(index, correct, rec):
    before = rec["accepted"]
    after = rec["after"]
    if set(after) != {"1", "2", "4"} or not int(after["1"]) <= int(after["2"]) <= int(after["4"]) <= int(before):
        raise ValueError("附加门槛导致错误放行或条件不全")
    return dict(number=index, correct=correct, acceptance=dict(legacy=before, **after))


def grade(a):
    seal(a)
    key = read(a.path / "truth.json")
    if key["packet"] != sha256(a.path / "packet/manifest.json"):
        raise ValueError("声程输入与答案不匹配")
    parent = a.source / "regional/newfield/path"
    prior = read(parent / "metrics.json")
    if prior["seals"] != sha256(parent / "checksums.json") or prior["packet"] != key["packet"]:
        raise ValueError("旧判分与输入不符")
    tables = {}
    for clock in CLOCKS:
        tests = {w: [] for w in LABELS}
        for i in range(1, COUNT + 1):
            snap = read(a.out / "predictions" / f"{i:02}-{clock}.json")
            for w, r in snap["results"].items():
                top = next(iter(r["top"]), None)
                d = None if not top else float(haversine_m(*key["refs"][i - 1], top["lat"], top["lon"]))
                expected = [
                    key["clips"][f"event_{n:03}"]["code"] for n in (2 * i - 1, 2 * i) if f"event_{n:03}" in key["clips"]
                ]
                correct = (
                    clock == "utc"
                    and w != "phase"
                    and d is not None
                    and d <= 1000
                    and (w == "original" or r["ids"] == expected)
                )
                if w in ("knots", "dense", "original"):
                    old = next(v for v in prior["results"][clock][MODEL + "/" + w]["rows"] if v["site"] == i)
                    if (
                        r["accepted"] != old["accepted"]
                        or d != old["error_m"]
                        or (clock == "utc" and correct != old["near" if w == "original" else "joint"])
                    ):
                        raise ValueError("与原先检索记录不一致")
                tests[w].append(row(i, correct, r))
        if any(len(v) != (COUNT if k == "original" else N) for k, v in tests.items()):
            raise ValueError("缺少近飞对照条件")
        tables[clock] = tests
    seals = {}
    for m in ("v1", MODEL):
        prior = read(a.out / (m + ".json"))
        directory = a.source / "us50"
        if m != "v1":
            directory = directory / m
        metrics = read(directory / "metrics.json")
        if prior["seal"] != sha256(directory / "sha256.json") or prior["seal"] != metrics["seal_sha256"]:
            raise ValueError("手机原声输入不符")
        seals[m] = prior["seal"]
        for clock in CLOCKS:
            rows = []
            for r, v in zip(prior["results"][clock], metrics[clock]["rows"], strict=True):
                if v["accepted"] != r["accepted"] or v["pair"] != r["pair"]:
                    raise ValueError("手机候选记录不一致")
                correct = (
                    clock == "utc"
                    and v["same_site"]
                    and v["error_m"] is not None
                    and v["error_m"] <= 1000
                    and v["matched"] == 2
                )
                rows.append(row(r["pair"], correct, r))
            if len(rows) != 20:
                raise ValueError("手机组数错误")
            tables[clock]["phone-" + m] = rows
    summary = {c: {w: totals(rows) for w, rows in cases.items()} for c, cases in tables.items()}
    doc = dict(
        schema="dopgeo.endpoint-audit/1",
        seals=sha256(a.out / "checksums.json"),
        phone=seals,
        primary_hz=2,
        parent=key["packet"],
        summary=summary,
        rows=tables,
    )
    save_once(a.out / "metrics.json", doc)
    for w, s in summary["utc"].items():
        wrong = summary["control"][w]["gates"]
        print(
            "STEP 端点判分",
            w,
            s["hit"],
            [(k, v["correct"], v["wrong"], wrong[k]["wrong"]) for k, v in s["gates"].items()],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["replay", "seal", "phone", "grade"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--path", type=Path, default=Path("/content/path_cases"))
    p.add_argument("--prior", type=Path, default=Path("/content/matched"))
    p.add_argument("--terrain", type=Path, default=Path("/content/terrain"))
    p.add_argument("--source", type=Path, default=Path("results"))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    dict(replay=replay, seal=seal, phone=phone, grade=grade)[a.action](a)
