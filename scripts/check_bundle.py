"""Verify the offline entry point from a file URL, including controls and mobile layouts."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

from .build_bundle import verify


def check(folder: Path, poster: Path | None = None):
    verify(folder)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(offline=True)
        page.set_default_timeout(8000)
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("request", lambda req: errors.append(req.url) if req.url.startswith(("http:", "https:")) else None)
        page.goto((folder / "index.html").resolve().as_uri())
        assert page.locator(".logo img").evaluate("el=>el.complete && el.naturalWidth >= 96")
        assert page.locator("#spectrum").evaluate("(el)=>el.width>0 && el._heat.width>0")
        for link in page.locator("a").all():
            href = link.get_attribute("href")
            assert href
            if not href.startswith(("https://github.com/", "#")):
                assert (folder / href).is_file(), href
        for width in (1280, 768, 390, 320):
            page.set_viewport_size({"width": width, "height": 920})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
            if width == 1280 and poster:
                page.screenshot(path=str(poster), full_page=True)
            initial = page.locator("#spectrum").evaluate("c=>c.toDataURL()")
            page.uncheck("#show")
            assert page.locator("#spectrum").evaluate("c=>c.toDataURL()") != initial
            page.check("#show")
        assert page.locator(".times").count() == 3
        page.locator(".runtime summary").click()
        assert page.locator(".runtime tbody tr").count() == 3
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        page.locator("nav a[href='#install']").click()
        assert page.locator("#install pre").first.is_visible()
        assert page.locator('a[download][href="colab.ipynb"]').is_visible()
        assert page.locator('a[download][href$=".whl"]').count() == 1
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        for target in ("demo", "overview"):
            page.locator(f"nav a[href='{target}/index.html']").click()
            assert page.url.endswith(f"/{target}/index.html")
            assert page.locator("body").inner_text().strip()
            page.go_back()
        assert not errors, errors
        browser.close()
    print("STEP 离线交接包通过 · 频谱开关、两份报告、安装说明、文件校验与 4 种宽度")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--poster", type=Path)
    args = parser.parse_args()
    check(args.bundle, args.poster)
