"""Offline browser checks for the results summary and an optional four-file analysis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

WIDTHS = (1280, 728, 390, 320)


def fit(page, width):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), width
    if page.locator("nav.tabs").count():
        assert page.locator("nav.tabs").evaluate("el => el.scrollWidth <= el.clientWidth+1")
    content = page.locator("body").inner_text()
    for bad in ("undefined", "NaN", "[object Object]", "null /", "Infinity"):
        assert bad not in content, (bad, width)
    assert "ERR_" not in content


def overview(page, path, poster=None):
    page.goto(path.resolve().as_uri())
    report = json.loads(page.locator("#metrics").text_content())
    assert report == json.loads(path.with_name("summary.json").read_bytes())
    assert len(report["real"]) >= 9 and report["real"][0]["n"] == 19
    assert [(r["hit"], r["n"], r["total"]) for r in report["real"][1:3]] == [(8, 9, 10), (7, 8, 10)]
    assert report["mixture"][0]["details"][1]["n"] == 12
    for width in WIDTHS:
        page.set_viewport_size({"width": width, "height": 890})
        page.locator("[data-page='evidence']").click()
        assert page.locator("#compare .bar b").all_text_contents() == ["29 / 40", "39 / 40", "6 / 9", "8 / 9"]
        if report["quartets"]:
            assert page.locator("#quartets tbody tr").count() == 3
            assert page.locator("#newGroups tbody tr").count() == 3
        if "live" in report["imports"]:
            live = report["imports"]["live"]["utc"]
            assert page.locator("#live-check .bar b").last.inner_text() == f"{live['released_joint']} / 9"
        fit(page, width)
        page.locator("[data-page='field']").click()
        if width == 1280 and poster:
            page.evaluate("document.fonts.ready")
            poster.parent.mkdir(parents=True, exist_ok=True)
            page.locator("#content section").first.screenshot(path=str(poster))
        for name in ("hit", "close", "accepted", "wrong"):
            page.locator(f"[data-key={name}]").click()
            assert page.locator(".plot .bar").count() == len(report["real"])
            for actual, row in zip(page.locator(".plot .bar b").all_text_contents(), report["real"], strict=True):
                total = row["n"] if name in ("hit", "close") else row["total"]
                assert actual == f"{row[name]} / {total}"
            fit(page, width)
        page.locator("summary").click()
        fit(page, width)
        assert page.locator("nav button").count() == 10
        page.locator("[data-page='paired']").click()
        for task in ("single", "phone", "field"):
            page.locator(f"[data-source='{task}']").click()
            fit(page, width)
            table = report["matched"][task]
            assert page.locator("#pairedTable tbody tr").count() >= 10
            if task == "single":
                for threshold in ("100", "250", "1000", "500"):
                    page.locator("#cutoff").select_option(threshold)
                    target = [f"{table['utc'][e][f'within_{threshold}m']} / 40" for e in ("dopgeo", "dopplerprint")]
                    assert page.locator("#headToHead .bar b").all_inner_texts()[:2] == target
                for weight, expected in ((100, "67.5 分"), (0, "87.5 分"), (60, "75.5 分")):
                    page.locator("#weight").fill(str(weight))
                    assert page.locator("#weighted .bar b").first.inner_text() == expected
            else:
                assert page.locator("#headToHead .bar b").all_inner_texts()[-2:] == ["0 / 10", "0 / 10"]
        page.locator("[data-source='single']").click()
        for i in range(1, 8):
            page.locator(f"[data-tab='{i + 1}']").click()
            assert page.locator("#content section").count() >= 1
            fit(page, width)
            if i == 1:
                assert len(report["close"]["sites"]) == 16
                for motion in ("reported", "arrival"):
                    page.locator("#movement").select_option(motion)
                    assert page.locator("#movement").input_value() == motion
                    fit(page, width)
                page.locator("summary").click()
                assert page.locator("details tbody tr").count() == 16
                fit(page, width)
            if i == 2:
                assert report["detection"]["n"] == 6095
                assert page.locator("#selection tbody tr").first.locator("td").all_inner_texts()[1:4] == [
                    "37 / 99",
                    "54",
                    "54",
                ]
                if report["datasec"]:
                    table = report["datasec"]["results"]["fixed"]["eligible"]
                    assert (
                        page.locator("#datasec tbody tr").first.locator("td").nth(5).inner_text()
                        == f"{table['recovered']} / {table['n']}"
                    )
                for source in ("clips", "stream", "fixed", "esc", "external"):
                    page.locator("#survey").select_option(source)
                    actual = page.locator(".sound .bar b").all_text_contents()
                    options = [r[source] for r in report["detection"]["rows"]]
                    expected = [f"{r['tp']} / {r['tp'] + r['fn']}" for r in options]
                    expected += [f"{r['fp']} / {r['tn'] + r['fp']}" for r in options]
                    assert actual == expected
                    if source == "esc":
                        assert "887 / 1920" in actual
                    fit(page, width)
                assert "2969 / 6016" in actual and "484 / 6016" in actual
                if report["detection"]["held"]:
                    assert "单独校准门槛" in page.locator("body").inner_text()
            if i == 3:
                assert "换掉声音" in page.locator("#content").inner_text()
                for emitter in ("knots", "dense"):
                    page.locator("#emitter").select_option(emitter)
                    values = page.locator("#synthetic .bar b").all_text_contents()
                    assert values == [
                        f"{4 if emitter == 'knots' else 2} / 14",
                        "7 / 14",
                        "7 / 14",
                        "14 / 14",
                        "14 / 14",
                    ]
                    fit(page, width)
                for hz in ("1", "4", "2"):
                    page.locator("#tolerance").select_option(hz)
                    checks = page.locator("#gates tbody tr")
                    assert checks.count() == 10
                    assert checks.first.locator("td").last.inner_text() == "5 → 0"
                    result = checks.last.locator("td").all_inner_texts()
                    assert result[2] == "3 / 19" and result[3] == ("2 → 0" if hz == "1" else "2 → 1")
                    assert result[-1] == ("1 → 1" if hz == "4" else "1 → 0")
                    fit(page, width)
            if i == 5:
                assert page.locator("#imports tbody tr").count() == 4
                assert page.locator("#imports tbody tr").last.locator("td").nth(4).inner_text() == "8 / 9"
            if i == 6:
                assert page.locator(".bar b").all_text_contents()[:3] == ["24 / 82", "24 / 82", "34 / 82"]
            if i == 7:
                assert "1105.5" in page.locator("#content").inner_text()
            if i == 4:
                for index in range(len(report["calibration"])):
                    page.locator("#method").select_option(str(index))
                    fit(page, width)
        page.locator("[data-page='field']").click()
        page.locator("[data-key=hit]").click()
    with page.expect_download() as export:
        page.locator("#csv").click()
    with (
        export.value.path().open(encoding="utf-8-sig", newline="") as first,
        path.with_name("field.csv").open(encoding="utf-8-sig", newline="") as second,
    ):
        assert list(csv.reader(first)) == list(csv.reader(second))
    page.goto(path.resolve().as_uri() + "#sound")
    page.reload()
    assert page.locator("#survey").input_value() == "external"
    page.emulate_media(color_scheme="dark")
    fit(page, 320)
    print(f"STEP 总览验收 · {len(report['real'])} 项录音对照 · 10 页 · 4 种宽度 · CSV 一致")


def recording(page, path):
    page.goto(path.resolve().as_uri())
    meta = json.loads(page.locator("#data").text_content())
    assert len(meta["files"]) == len(meta["passages"]) == 4
    for w in WIDTHS:
        page.set_viewport_size({"width": w, "height": 880})
        for option in ("model", "tone"):
            page.locator("#layer").select_option(option)
            page.wait_for_function("""() => {
              const plots=Array.from(document.querySelectorAll("#passages canvas"));
              return plots.length===4 && plots.every(x=>x.width===Math.max(220,x.clientWidth) &&
                  x.height===x.clientHeight && x.getContext("2d").getImageData(12,8,1,1).data[3]>0);
            }""")
            if any(w.get("local") for w in meta["passages"]):
                assert "补查区间" in page.locator("#passages").inner_text()
            if option == "model" and meta.get("search", {}).get("endpoint_hz"):
                assert "±2 Hz" in page.locator("#passages").inner_text()
                assert "开头" in page.locator("#passages").inner_text()
            fit(page, w)
        for key in ("model", "split"):
            page.locator("#" + key).uncheck()
            page.locator("#" + key).check()
    with page.expect_download() as export:
        page.locator("#download").click()
    assert json.loads(export.value.path().read_bytes()) == meta
    print("STEP 文件报告验收 · 四个频谱尺寸 · 叠图 · 4 种宽度 · 导出一致")


def check(path, analysis=None, poster=None):
    with sync_playwright() as api:
        browser = api.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 840}, offline=True)
        page.set_default_timeout(8000)
        issues = []
        page.on("pageerror", lambda err: issues.append(str(err)))
        page.on("request", lambda req: issues.append(req.url) if req.url.startswith(("http:", "https:")) else None)
        overview(page, path, poster)
        if analysis:
            recording(page, analysis)
        browser.close()
        assert not issues, issues


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--analysis", type=Path)
    p.add_argument("--poster", type=Path)
    args = p.parse_args()
    check(args.path, args.analysis, args.poster)
