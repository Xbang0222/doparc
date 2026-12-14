"""Human and machine-readable installation diagnostics."""

from __future__ import annotations

import json

from ..catalog import CHECKS


def cmd_doctor(args):
    from ..diagnostics import diagnose

    info = diagnose(args.require)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        labels = {"core": "核心", "media": "音频与视频", "web": "网页依赖", "native": "Rust 扩展", "gpu": "CUDA"}
        print(f"dopgeo {info['version']} · Python {info['python']} · {info['system']} {info['architecture']}")
        if info["git_rev"]:
            print("源码提交", info["git_rev"][:12])
        for name, check in info["checks"].items():
            status = "可用" if check["ready"] else ("缺少" if check["required"] else "可选")
            details = check.get("device") or check.get("version") or check["hint"] or ""
            print(f"[{status}] {labels[name]}  {details}".rstrip())
        print("搜索后端", (info["backend"] or "不可用").upper())
    if not info["ok"]:
        raise SystemExit(1)


def register(sub):
    cmd = sub.add_parser("doctor", help="离线检查安装、媒体解码、网页和加速依赖")
    cmd.add_argument("--require", action="append", default=[], choices=CHECKS, help="把某项列为必需，可重复指定")
    cmd.add_argument("--json", action="store_true", help="输出机器可读的环境检查结果")
    cmd.set_defaults(fn=cmd_doctor)
