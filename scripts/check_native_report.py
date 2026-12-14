"""Run the compiled acoustic screen outside the checkout and verify its offline HTML."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright


def check(binary: Path):
    program = binary.resolve(strict=True)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        output = folder / "screen.html"
        subprocess.run([program, "demo", "--html", "--out", output], check=True, timeout=30, cwd=tmp)
        browser = pw.chromium.launch()
        errors = []
        for width in (320, 390, 768, 1280):
            page = browser.new_page(offline=True, viewport={"width": width, "height": 900})
            page.set_default_timeout(5000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda req: errors.append(req.url) if not req.url.startswith("file:") else None)
            page.goto(output.as_uri())
            assert page.locator("section").count() == 2
            assert page.locator(".model").first.is_visible()
            page.locator("#fit").uncheck()
            assert not page.locator(".model").first.is_visible()
            page.locator("#fit").check()
            page.locator("#review").check()
            assert page.locator("section:visible").count() == 1
            page.locator("#review").uncheck()
            page.locator("summary").first.click()
            assert page.locator("details svg").first.is_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), width
            page.close()
        browser.close()
        assert not errors, errors
    print("STEP 独立 Rust 报告通过 · 候选筛选、拟合线、第二音调、四种宽度、无外部请求")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    check(parser.parse_args().binary)
