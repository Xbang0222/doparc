"""Command-line entry point. Help and version work even before optional drivers load."""

from __future__ import annotations

import argparse

from . import __version__
from .commands import audio, doctor, recordings, research, search, tracks


def parser():
    root = argparse.ArgumentParser(
        prog="dopgeo",
        description="用飞机多普勒与公开航迹检验录音时空一致性",
        epilog="第一次使用可运行 dopgeo demo 生成离线示例。用 dopgeo <命令> --help 查看参数。",
    )
    root.add_argument("--version", action="version", version=f"dopgeo {__version__}")
    sub = root.add_subparsers(dest="cmd", required=True, metavar="命令")
    for module in (doctor, recordings, research, tracks, audio, search):
        module.register(sub)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
