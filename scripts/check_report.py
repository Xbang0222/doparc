"""Offline browser integration checks. Run with Playwright and its Chromium shell."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(report):
    with sync_playwright() as pw:
        browser=pw.chromium.launch()
        page=browser.new_page(viewport={"width":1280,"height":880},offline=True)
        errors,requests=[],[]
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.on("request",lambda req:requests.append(req.url) if req.url.startswith(("http:","https:")) else None)
        page.goto(report.resolve().as_uri())
        page.set_default_timeout(5000)
        page.locator("#decision").wait_for()
        groups=json.loads(page.locator("#data").text_content())["groups"]
        n=sum(len(g["cases"]) for g in groups)
        for width in (1280,728,390,320):
            page.set_viewport_size({"width":width,"height":820})
            for area in ("compare","method","inspect"):
                page.locator(f"[data-tab={area}]").click()
                assert page.locator("#"+area).is_visible()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),(width,area)
        page.locator("#model").uncheck()
        page.locator("#split").uncheck()
        page.locator("#model").check()
        page.locator("#split").check()
        page.locator("#tableButton").click()
        assert page.locator("#raw").is_visible()
        page.locator("#tableButton").click()
        for i,g in enumerate(groups):
            page.locator("[data-tab=compare]").click()
            page.locator(f'[data-exp="{i}"]').click()
            assert page.locator("#kind").input_value()==g["kind"]
            assert page.locator("#profile").input_value()==g["profile"]
            assert page.locator("#suite").input_value()==g["suite"]
            for case in g["cases"]:
                if len(g["cases"])>1:
                    page.locator("#pair").select_option(str(case["pair"]))
                expected=sum(chart is not None for chart in case["charts"])
                assert page.locator("#pictures canvas").count()==expected
                decision=page.locator("#decision").text_content()
                assert (decision!="拒答")==case["accepted"]
            if len(g["cases"])>1:
                page.locator("#prev").click()
                page.locator("#next").click()
            page.locator("#filter").select_option("false")
            if page.locator("#empty").is_visible():
                page.locator("#reset").click()
            else:
                page.locator("#filter").select_option("all")
        for action in ("csv","json","saveFigure"):
            if page.locator("#"+action).is_disabled():
                continue
            with page.expect_download() as downloaded:
                page.locator("#"+action).click()
            file=downloaded.value.path()
            if action=="csv":
                assert len(list(csv.reader(file.read_text(encoding="utf-8-sig").splitlines())))==n+1
            elif action=="json":
                assert len(json.loads(file.read_bytes())["groups"])==len(groups)
            else:
                assert file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert not errors and not requests,(errors,requests)
        assert not page.locator("#error").is_visible()
        browser.close()
        print(f"STEP 离线报告通过 · {len(groups)} 个实验 · {n} 组 · 4 种宽度 · 无外部请求")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    check(p.parse_args().report)
