"""Exercise the installed loopback app with Chromium, media generated on the test host only."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright


def wait_for_server(server, url):
    for _ in range(200):
        if server.poll() is not None:
            raise RuntimeError("网页服务提前终止")
        try:
            with urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.15)
    raise TimeoutError("服务没有就绪")


def check(page, url, folder, poster, mobile):
    issues = []
    offsite = []
    page.on("pageerror", lambda exc: issues.append(str(exc)))
    page.on(
        "request",
        lambda r: (
            offsite.append(r.url) if r.url.startswith(("http:", "https:")) and not r.url.startswith(url) else None
        ),
    )
    page.on("console", lambda m: issues.append(m.text) if m.type == "error" else None)
    page.set_default_timeout(30000)
    page.goto(url)
    for width in [1280, 768, 390, 320]:
        page.set_viewport_size(dict(width=width, height=866))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        if width == 1280 and poster:
            page.screenshot(path=str(poster), full_page=True)
        if width == 390 and mobile:
            page.screenshot(path=str(mobile), full_page=True)
    page.locator("#submit").click()
    assert "先选择" in page.locator("#error").inner_text()
    media = folder / "original-private-camera.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=gray:size=96x64:rate=5:duration=36",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.36*sin(2*PI*(260*t-1.4*t*t)):s=16000:d=36",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-metadata",
            "creation_time=2026-06-10T12:00:00Z",
            "-shortest",
            str(media),
        ],
        check=True,
    )
    page.locator("#pick").set_input_files(media)
    page.locator('[value="near"]').check()
    page.locator("#lat").fill("42.345678")
    page.locator("#lon").fill("-75.123456")
    page.locator("#delay").select_option("custom")
    page.locator("#clock").select_option("metadata")
    page.locator("#recover").check()
    for width in [320, 390, 820, 1024]:
        page.set_viewport_size(dict(width=width, height=850))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), width
    page.locator("#submit").click()
    page.locator("#open").wait_for(state="visible", timeout=90000)
    frame = page.frame_locator("#report")
    frame.locator("#title").wait_for()
    payload = frame.locator("#data").text_content()
    item = json.loads(payload)
    assert item["files"][0]["video"] and item["files"][0]["clock"] == "metadata"
    assert item["area_radius_m"] == 4000 and item["recover_short"] and item["clock"]["low"] == -30
    assert item["selected"] == 1 and item["missing_dates"] == ["2026-06-10"], item["reasons"]
    assert "42.345678" not in payload and "-75.123456" not in payload and media.name not in payload
    assert item["candidate"] is None
    assert page.locator("#submit").is_enabled()
    page.locator('[value="joint"]').check()
    page.locator("#clock").select_option("manual")
    page.locator("#delay").select_option("live")
    page.locator(".stamp input").first.fill("2026-06-10T12:45:23")
    page.locator(".stamp input").last.fill("+08:00")
    assert page.locator("#form").evaluate("f=>f.checkValidity()")
    page.locator("#submit").click()
    page.locator("#open").wait_for(state="visible", timeout=90000)
    live = json.loads(frame.locator("#data").text_content())
    assert live["files"][0]["clock"] == "supplied" and live["clock"]["high"] == 60
    assert "insufficient_passages" in live["reasons"]
    page.locator("#clear").click()
    assert page.locator("#files li").count() == 0
    assert not issues and not offsite, (issues, offsite)
    print("STEP 网页实测通过 · 手机与桌面布局、视频、手动和创建时间、直播、缺库、报告、无站外请求", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", required=True, type=Path)
    p.add_argument("--poster", type=Path)
    p.add_argument("--mobile", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}/"
        server = subprocess.Popen(
            [
                str(a.python),
                "-m",
                "dopgeo",
                "serve",
                "--port",
                str(port),
                "--out",
                str(folder / "out"),
                "--archive",
                str(folder / "archive"),
                "--backend",
                "cpu",
            ],
            env={**os.environ, "TMPDIR": str(folder)},
        )
        try:
            wait_for_server(server, base)
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                try:
                    check(browser.new_page(), base, folder, a.poster, a.mobile)
                finally:
                    browser.close()
            assert not any(folder.glob("dopgeo-*"))
            assert len(list(folder.glob("out/*/index.html"))) == 2
            assert not any(folder.rglob("*.pcm")) and not any(folder.rglob("private-ranking.json"))
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
