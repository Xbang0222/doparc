"""Check the tracked release surface, never untracked work or historical archives."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

from .source import MANIFEST, export, revision, source_paths

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DIRS = {
    "artifacts", "runs", "logs_colab", "data", "target", ".venv", "__pycache__", ".cache", "node_modules",
    ".private", ".ipynb_checkpoints", ".wheel-env", "dist", "build",
}
LOCAL_FILES = {"private-ranking.json", "study.json", "id_rsa", "id_ed25519", "credentials.json", "cookies.txt"}
BINARY = set(
    "aac aiff amr avi caf flac m4a m4v mkv mov mp3 mp4 ogg opus pcm wav webm parquet npy npz h5 zip tar gz log "
    "pem p12 key sqlite sqlite3 db whl dylib so pyd pyc tgz 7z rar bz2 xz incomplete partial".split()
)
PRIVATE = re.compile(
    r"(?:^|[._-])(?:lat(?:itude)?|lon(?:gitude)?|lng|callsign|icao(?:24)?|audio_path|original_name|"
    r"api_key|access_token|password|private_key|flight_id|track_id)(?:[0-9]+)?(?:$|[._-])", re.I
)
RISK = re.compile(
    r"[/]Users/[^/\s]+/|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|[?&](?:access_token|X-Amz-Signature)=", re.I
)
LINK = re.compile(r"""\]\(\s*<?([^)\s>]+)>?(?:\s+["'][^)]*)?\)|(?:src|href)=["']([^"']+)["']""")


def private_fields(value):
    if isinstance(value, dict):
        for name, item in value.items():
            if PRIVATE.search(name):
                yield name
            yield from private_fields(item)
    if isinstance(value, list):
        for item in value:
            yield from private_fields(item)


def inspect_file(path, files, root=ROOT):
    name = path.name.lower()
    ext = path.suffix.lower().lstrip(".")
    if (
        LOCAL_DIRS.intersection(part.lower() for part in path.parts[:-1])
        or name in LOCAL_FILES
        or path.as_posix().lower() == MANIFEST.lower()
        or name.startswith(".env")
        or ext in BINARY
        or (root / path).is_symlink()
    ):
        yield "包含本地文件、媒体、凭据或生成物"
        return
    if ext == "png" and (path.parts[:2] == ("docs", "assets") or path.as_posix() == "src/dopgeo/web/doparc.png"):
        if (root / path).read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            yield "PNG 文件签名不符"
        return
    raw = (root / path).read_bytes()
    if b"\x00" in raw:
        yield "未列入允许范围的二进制文件"
        return
    text = raw.decode("utf-8-sig")
    if RISK.search(text):
        yield "含个人路径、私钥或签名链接"
    if ext == "ipynb":
        cells = json.loads(text)["cells"]
        if any(c.get("outputs") or c.get("attachments") or c.get("execution_count") is not None for c in cells):
            yield "笔记本含有运行历史、输出或附件"
    if path.parts[0] == "results" and ext == "csv":
        import csv

        header = next(csv.reader(text.splitlines()), [])
        if any(PRIVATE.search(k.strip()) for k in header):
            yield "疑似私有结果表头"
    if path.parts[0] == "results" and ext == "json":
        names = sorted(set(private_fields(json.loads(text))))
        if names:
            yield "疑似私有结果字段 " + ", ".join(names)
    if ext == "md":
        for link in LINK.finditer(re.sub(r"```.*?```", "", text, flags=re.S)):
            target = urlsplit(link[1] or link[2])
            if target.scheme or target.netloc or not target.path:
                continue
            dest = (root / path.parent / unquote(target.path)).resolve()
            if not dest.is_relative_to(root) or dest.relative_to(root) not in files:
                yield "本地链接指向未提交的路径 " + target.path


def check(paths, root=ROOT):
    files = {p for path in paths for p in (path, *path.parents)}
    for path in paths:
        for reason in inspect_file(path, files, root):
            yield f"{path} · {reason}"
    init = (root / "src/dopgeo/__init__.py").read_text(encoding="utf-8")
    cff = yaml.safe_load((root / "CITATION.cff").read_bytes())
    version = re.search(r'^__version__ = "([^"]+)"', init, re.M)
    if not version or cff.get("version") != version[1]:
        yield "CITATION.cff 与 Python 包版本不同"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list", type=Path, help="在不含 .git 的归档中，传入同一提交的 git ls-files -z 清单")
    mode.add_argument("--export", type=Path, help="从干净提交生成带校验清单的源码包")
    mode.add_argument("--revision", action="store_true", help="获取干净检出或已校验源码包的提交号")
    args = p.parse_args()
    if args.revision:
        print(revision(ROOT))
        return
    if args.list:
        paths = [Path(part.decode()) for part in args.list.read_bytes().split(b"\0") if part]
    else:
        paths = source_paths(ROOT)
    if not paths or any(p.is_absolute() or ".." in p.parts for p in paths):
        raise SystemExit("无效的版本清单")
    errors = list(check(paths))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"STEP 提交范围通过 · {len(paths)} 个文件，含本地文档链接、结果字段与版本核验")
    if args.export:
        version = yaml.safe_load((ROOT / "CITATION.cff").read_bytes())["version"]
        print("STEP 源码包", export(ROOT, args.export, paths, version))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc
