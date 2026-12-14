"""List runnable studies without importing optional GPU and audio dependencies."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

GROUPS = {
    "us50": "手机录音与全美盲测",
    "field": "连续声景与航迹",
    "forest": "东北森林实录",
    "regional": "区域、选段与证据诊断",
    "stress": "短时与干扰测试",
    "transfer": "跨来源声音筛查",
    "paired": "同输入工具对照",
}


def commands(group):
    root = Path(__file__).parent
    for f in sorted((root / group).glob("*.py")):
        if f.stem.startswith("_"):
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        if not any(isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) for n in tree.body):
            continue
        hint = (ast.get_docstring(tree) or "查看 --help 获取参数").splitlines()[0]
        yield f"python -m experiments.{group}.{f.stem}", hint


def main(argv=None):
    p = argparse.ArgumentParser(description="从仓库根目录运行。查询目录不会启动实验或下载数据。")
    p.add_argument("group", nargs="?", choices=GROUPS, help="显示一组实验的入口")
    args = p.parse_args(argv)
    if not args.group:
        for group, description in GROUPS.items():
            print(f"python -m experiments {group:<10} {description}")
        print("python -m experiments.overview results results/overview   重建离线研究报告")
        return
    print(GROUPS[args.group])
    for command, hint in commands(args.group):
        print(f"{command} --help\n  {hint}")


if __name__ == "__main__":
    main()
