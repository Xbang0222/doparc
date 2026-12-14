"""Render the README's two views from the synthetic demo, without a network connection."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]

PAGE = """<!doctype html><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;padding:28px 32px 19px;background:#102439;color:#f4fbff;
font:16px 'Liberation Sans',Arial,sans-serif}header,article,footer{display:flex;justify-content:space-between}
header,footer{align-items:center}header{margin-bottom:13px}
header strong,footer{font:600 13px 'Liberation Mono',monospace;letter-spacing:1.45px}
header strong{color:#74dfd0}header span{color:#b9d0dd;font-size:14px}
article{gap:24px}section{flex:1;min-width:0}h2{font-size:23px;letter-spacing:-.5px;margin:6px 0 1px}
b{color:#77d8cd;font:500 16px 'Liberation Mono',monospace;margin-right:9px}
canvas{width:100%;height:223px;display:block}
footer{margin-top:15px;padding-top:15px;border-top:1px solid #334b60;color:#bad1df;letter-spacing:0;font-size:13px}
em{display:inline-block;width:30px;border-top:3px dashed #ffac56;margin-right:10px;vertical-align:middle}
</style>
<header><strong>DOPARC &nbsp; / &nbsp; ACOUSTICS</strong><span>Synthetic flyover &nbsp; · &nbsp; 32 s</span></header>
<article><section><h2><b>01</b>Recorded spectrum</h2><canvas id="a"></canvas></section>
<section><h2><b>02</b>Flight-track prediction</h2><canvas id="b"></canvas></section></article>
<footer><span>Same audio in both panels</span><span><em></em>Modelled frequency</span></footer>"""


def draw(study: Path, output: Path):
    data = json.loads(study.read_bytes())
    if [(g["suite"], g["kind"]) for g in data["groups"]] != [("demo", "tone"), ("demo", "background")]:
        raise ValueError("Only the synthetic control can be illustrated")
    chart = data["groups"][0]["cases"][0]["charts"][0]
    if not 31 < chart["t1"] - chart["t0"] <= 32:
        raise ValueError("The demo duration changed. Review the caption.")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1064, "height": 180}, device_scale_factor=1.5)
        page.set_content(PAGE)
        page.add_script_tag(path=ROOT / "src/dopgeo/reporting/charts.js")
        page.evaluate("""d=>{for (const id of ['a','b']) {
          spectrum(document.getElementById(id),d,{model:id==='b',split:false});
        }}""", chart)
        assert page.evaluate("document.querySelector('#a').toDataURL()!==document.querySelector('#b').toDataURL()")
        page.screenshot(path=str(output), full_page=True)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.study, args.output)
