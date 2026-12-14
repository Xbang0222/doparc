"""四种筛查办法。全部分数先保存，来源与性能比较分别校验。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from dopgeo.screening import Detector
from experiments.transfer.esc50 import MODEL, compare, publish
from experiments.transfer.representations import YAMNET
from experiments.transfer.screen import fit_model, stats

MODES = ("A", "B", "C", "D")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root, kind):
    with np.load(root / (kind + ".npz"), allow_pickle=False) as z:
        data = dict(z)
    n = data["count"].sum()
    if data["kind"].item() != kind or data["yamnet"].item() != YAMNET["saved_model.pb"]:
        raise ValueError("特征来源错误")
    if not np.issubdtype(data["count"].dtype, np.integer) or np.any(data["count"] < 0):
        raise ValueError("非法窗口计数")
    for k in ("spectrum", "deep"):
        if data[k].shape[0] != n or not np.isfinite(data[k]).all():
            raise ValueError("片段特征无效")
    return data


def design(data, k, mask):
    if k in ("A", "B"):
        return data["spectrum"][mask]
    if k == "C":
        return data["deep"][mask]
    if k == "D":
        return np.column_stack([data["spectrum"][mask], data["deep"][mask]])
    raise ValueError(k)


def group_weights(group):
    """同一来源平分录音权重，整个子集权重为一。"""
    if not len(group):
        raise ValueError("没有合格的训练文件")
    _, inv, n = np.unique(group, return_inverse=True, return_counts=True)
    return 1.0 / (len(n) * n[inv])


def negatives(esc, fold):
    eligible = ~np.isin(esc["label"], ["airplane", "helicopter"])
    withdrawn = esc["source"][esc["fold"] == fold]
    return eligible & ~np.isin(esc["source"], withdrawn)


def train(au, esc, model, fold):
    if sha(model) != MODEL:
        raise ValueError("基线已变动")
    frozen = Detector.load(model)
    predictors = {"A": (frozen.weights, frozen.bias)}
    group = np.repeat(np.arange(len(au["count"])), au["count"])
    keep = au["train"][group]
    y = au["label"][group[keep]]
    use = negatives(esc, fold)
    if not set(np.unique(y)) == {0, 1} or np.any(esc["count"] != 1) or len(y) != 7062:
        raise ValueError("训练集合不完整")
    w = np.zeros(len(y))
    for value, fraction in ((0, 0.25), (1, 0.5)):
        w[y == value] = group_weights(group[keep][y == value]) * fraction
    weights = np.r_[w, 0.25 * group_weights(esc["source"][use])]
    weights *= len(weights)
    labels = np.r_[y, np.zeros(int(use.sum()), dtype=int)]
    for mode in MODES[1:]:
        x = np.concatenate([design(au, mode, keep), design(esc, mode, use)])
        predictors[mode] = fit_model(x, labels, weights)
    return predictors


def predict(dataset, predictors, mask=slice(None)):
    answers = {}
    for k in MODES:
        weights, bias = predictors[k]
        pred = expit(design(dataset, k, mask) @ weights + bias)
        if not np.isfinite(pred).all():
            raise ValueError("筛查算法异常")
        answers[k] = pred
    return answers


def seal(path, scores):
    doc = {k: v.tolist() for k, v in scores.items()}
    value = publish(path, doc)
    return value, {k: np.asarray(v) for k, v in json.loads(path.read_bytes()).items()}


def save_models(folder, models):
    return publish(folder / "models.json", {k: dict(w=w.tolist(), b=float(b)) for k, (w, b) in models.items()})


def restore(folder):
    prior = json.loads((folder / "transfer.json").read_bytes())
    if prior["heads"] != sha(folder / "models.json"):
        raise ValueError("线性模型未封存")
    return {k: (np.asarray(v["w"]), v["b"]) for k, v in json.loads((folder / "models.json").read_bytes()).items()}


def clips(values, count):
    if len(values) != sum(count) or min(count) < 1:
        raise ValueError("片段归属不完整")
    return np.split(values, np.cumsum(count)[:-1])


def phone_hits(values, count, *, threshold=0.5):
    flags = clips(values >= threshold, count)
    return dict(
        n=len(flags),
        middle=sum(bool(x[len(x) // 2]) for x in flags),
        adjacent=sum(bool(np.any(x[:-1] & x[1:])) for x in flags),
        any_window=sum(bool(x.any()) for x in flags),
    )


def verify(rows, root):
    def read(name):
        return json.loads((root / name).read_bytes())

    for a, b in (
        (rows["clips"], read("aerosonic/clips.json")["test"]["spectrum"]),
        (rows["stream"], read("aerosonic/stream.json")["overall"]["spectrum"]),
        (rows["phone"], read("aerosonic/cross.json")),
        (rows["esc"]["fixed"], read("esc50/metrics.json")["fixed"]),
    ):
        keys = ("middle", "adjacent", "any_window") if "middle" in a else ("n", "tp", "fp", "fn", "tn")
        if any(a[k] != b[k] for k in keys):
            raise ValueError(f"未重现原始参考分数 {a} != {[b[k] for k in keys]}")


def run(root, model, out, reference):
    out.mkdir(exist_ok=True, parents=True)
    au, esc, stream, phone = (load(root, k) for k in ("au", "esc", "stream", "phone"))
    esc_preds = {k: np.full(2000, np.nan) for k in MODES}
    for fold in range(1, 6):
        current = esc["fold"] == fold
        if sum(current) != 400:
            raise ValueError("ESC 分组不正确")
        predictions = predict(esc, train(au, esc, model, fold), current)
        for k in MODES:
            esc_preds[k][current] = predictions[k]
        print(f"STEP 按原始来源留出 · {fold}/5", flush=True)
    full = train(au, esc, model, None)
    hashes = {}
    hashes["esc"], e = seal(out / "esc.json", esc_preds)
    test = ~au["train"]
    if test.sum() != 416 or not np.all(au["count"][test] == 1):
        raise ValueError("需要全部发布方测试录音")
    mask = np.repeat(test, au["count"])
    hashes["au"], a = seal(out / "au.json", predict(au, full, mask))
    hashes["stream"], s = seal(out / "stream.json", predict(stream, full))
    hashes["phone"], p = seal(out / "phone.json", predict(phone, full))
    valid = stream["label"] != -1
    if valid.sum() != 3801 or np.any(stream["count"] != 720) or len(phone["count"]) != 40:
        raise ValueError("筛查样本不完整")
    summary = {}
    for k in MODES:
        summary[k] = dict(
            esc=compare(esc["label"], e[k]),
            clips=stats(au["label"][test], a[k]),
            stream=stats(stream["label"][valid], s[k][valid]),
            phone=phone_hits(p[k], phone["count"]),
        )
    verify(summary["A"], reference)
    doc = dict(
        schema="dopgeo.screen-transfer/1",
        baseline=MODEL,
        threshold=0.5,
        heads=save_models(out, full),
        seals=hashes,
        features={k: sha(root / (k + ".npz")) for k in ("au", "stream", "phone", "esc")},
        results=summary,
    )
    publish(out / "transfer.json", doc)
    print("STEP 基线四套录音计数完全重现")
    for k, v in summary.items():
        print(
            "STEP 模型",
            k,
            "命中/误报",
            [(r["tp"], r["fp"]) for r in (v["esc"]["fixed"], v["clips"], v["stream"])],
            v["phone"],
        )


def permitted(baseline, alternative, prior, other):
    """在看外部数据结果前固定的最低迁移条件。"""

    def rate(r):
        return r["fp"] / (r["fp"] + r["tn"])

    return dict(
        at_least_half_reduction=rate(alternative) <= rate(baseline) / 2,
        external_recall=alternative["recall"] >= baseline["recall"] - 0.05,
        continuous_recall=other["stream"]["recall"] >= prior["stream"]["recall"] - 0.05,
        phone_adjacent=other["phone"]["adjacent"] / other["phone"]["n"]
        >= prior["phone"]["adjacent"] / prior["phone"]["n"] - 0.05,
    )


def evaluate_fsd(root, out):
    fsd = load(root, "fsd")
    models = restore(out)
    prior = json.loads((out / "transfer.json").read_bytes())
    sealed, values = seal(out / "external-predictions.json", predict(fsd, models))
    if not set(fsd["count"]) <= {0, 1}:
        raise ValueError("每个 FSD 来源最多一个片段")
    keep = fsd["count"] > 0
    y = fsd["label"][keep]
    if not set(y) == {0, 1, 2}:
        raise ValueError("FSD 类别缺失")
    other = y != 1
    runs = {k: dict(aircraft=stats(y > 0, v), fixed=stats(y[other] == 2, v[other])) for k, v in values.items()}
    older = prior["results"]
    for k in MODES:
        v = runs[k]
        if k != "A":
            v["checks"] = permitted(runs["A"]["aircraft"], v["aircraft"], older["A"], older[k])
            v["eligible"] = all(v["checks"].values())
        print("STEP 新来源判分", k, v["aircraft"], v.get("checks"))
    excluded = dict(overlap=int(fsd["overlap"]), license=int(fsd["restricted"]), short=int(sum(~keep)))
    if sum(excluded.values()) + len(y) != int(fsd["pool"]):
        raise ValueError("FSD 筛选数量不符")
    report = dict(
        schema="dopgeo.external-5s/1",
        source="Fonseca et al., FSD50K, Zenodo 4060432",
        threshold=0.5,
        features=sha(root / "fsd.npz"),
        heads=prior["heads"],
        selection=fsd["selection"].item(),
        seal=sealed,
        pool=int(fsd["pool"]),
        excluded=excluded,
        n=len(y),
        primary="C",
        results=runs,
        licenses={k.item(): int(sum(fsd["license"][keep] == k)) for k in np.unique(fsd["license"][keep])},
    )
    publish(out / "external.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("develop", "external"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results/transfer"))
    a = parser.parse_args()
    if a.action == "develop":
        run(a.root, a.model, a.out, a.reference)
    else:
        evaluate_fsd(a.root, a.out)
