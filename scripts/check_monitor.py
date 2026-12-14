"""Browser test for active-only polling and one-off viewing of archived machines."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

if __package__:
    from .dispatch_colab import dashboard
else:  # Also support direct execution on hosts that only copy these small scripts.
    from dispatch_colab import dashboard
if __package__:
    from .monitor_registry import update
else:  # Also support direct execution on hosts that only copy these small scripts.
    from monitor_registry import update


def check(directory):
    shutil.copyfile(Path(__file__).with_name("monitor.html"), directory / "index.html")
    update(directory, "create", ["working", "closed", "stale"])
    for name in ("working", "closed", "stale"):
        dest = directory / name
        dest.mkdir()
        (dest / "live.js").write_text(f"window.reads=window.reads||{{}}; reads.{name}=(reads.{name}||0)+1;")
    update(directory, "confirm", ["closed"])
    update(directory, "end", ["stale"])
    task = dict(
        schema="dopgeo.batch/1",
        dataset="forest",
        timestamp=time.time(),
        elapsed_s=8.0,
        state="running",
        total=100,
        done=31,
        reused=2,
        retries=1,
        remaining_s=76,
        nodes={
            "working": dict(current="12 · control", device="A100", seconds_per_job=0.42, complete=29, offline=False)
        },
    )
    dashboard(directory, task)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((directory / "index.html").resolve().as_uri())
        page.wait_for_function("window.reads?.working === 1")
        assert page.evaluate("Object.keys(reads)") == ["working"]
        assert page.locator("#nodes article").count() == 1
        card = page.evaluate("taskLabel('archive','STEP FSD50K 汇总 · 6 卷 · 71/275 分片')")
        assert card["done"]==71 and card["total"]==275 and "6 卷" in card["detail"]
        for label,done,total,unit in (
            ("近飞批次 · 8/24 · 已检索 10 次",8,24,"组"),
            ("直播批次 · 9/20 · 第 2/10 组 · control",9,20,"组"),
            ("事后航迹与声音复核 · control · 2/12 站",14,24,"组"),
            ("参考点补考 · phone · 2/18",2,18,"组"),
            ("DataSEC 原始包 · DATASEC.zip · 11/69 分片",11,69,"块"),
            ("DataSEC 真实音频 · 400/4292",400,4292,"份"),
        ):
            card=page.evaluate("x=>taskLabel('source','STEP '+x)",label)
            assert (card["done"],card["total"],card["unit"])==(done,total,unit)
        page.wait_for_selector("#batch", state="visible")
        assert page.locator("#progressText").inner_text().startswith("31 / 100")
        assert "1 分 16 秒" in page.locator("#eta").inner_text()
        assert "第 12 · 错时" in page.locator("#workload").inner_text()
        assert not page.locator("#archived").is_visible()
        assert "确认关机" in page.locator("#archive-label").inner_text()
        page.click("#archive-label")
        page.wait_for_function("reads.closed===1 && reads.stale===1")
        assert page.locator("#archived .state").all_text_contents() == ["已关机", "采集结束"]
        for width in (1280, 728, 390, 320):
            page.set_viewport_size({"width": width, "height": 880})
            assert page.evaluate("document.body.scrollWidth <= innerWidth")
        page.evaluate("refresh()")
        page.wait_for_function("reads.working >= 2")
        assert page.evaluate("reads.closed===1 && reads.stale===1")
        dashboard(directory, dict(task, state="complete", done=100, timestamp=time.time()))
        page.evaluate((directory / "batch.js").read_text())
        assert not page.locator("#batch").is_visible()
        update(directory, "confirm", ["working"])
        page.evaluate((directory / "cluster.js").read_text())
        assert page.locator("#nodes article").count() == 0
        assert page.locator("#idle").is_visible()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    start = time.monotonic()
    with TemporaryDirectory() as temp:
        check(Path(temp))
    print(f"STEP 监控验收通过 · 已关机不轮询 · 4 种宽度 · {time.monotonic() - start:.1f} 秒")
