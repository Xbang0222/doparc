"""Standalone recording audit with no raw media, names, absolute clock, aircraft IDs or coordinates."""
from __future__ import annotations

import json
from importlib.resources import files


def write_analysis(out, data):
    assets=files("dopgeo.reporting")
    def part(name):
        return assets.joinpath(name).read_text(encoding="utf-8")
    raw=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":"))
    encoded=raw.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    html=(part("recording.html").replace("/*css*/",part("study.css"))
          .replace("/*charts*/",part("charts.js"))
          .replace("/*logic*/",part("recording.js"))
          .replace("/*input*/",encoded))
    out.mkdir(parents=True,exist_ok=True)
    (out/"analysis.json").write_text(raw,encoding="utf-8")
    (out/"index.html").write_text(html,encoding="utf-8")
