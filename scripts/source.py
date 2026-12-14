"""Export one clean Git revision and verify its files without Git on the receiving host."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from dopgeo.provenance import MANIFEST, SCHEMA, revision, source_git, verified_inventory


def source_paths(root: Path) -> list[Path]:
    if not (root / ".git").exists():
        return verified_inventory(root)[1]
    manifest = source_git(root, "ls-files", "-z")
    return [Path(part.decode()) for part in manifest.split(b"\0") if part]


def stamp(archive: Path, prefix: str, sha: str, paths: list[Path]) -> None:
    """Add a deterministic manifest to Git's own ZIP, retaining executable bits and the commit comment."""
    with ZipFile(archive, "a") as z:
        members = [info.filename for info in z.infolist() if not info.is_dir()]
        expected = sorted(p.as_posix() for p in paths)
        if (
            z.comment != sha.encode()
            or not expected
            or MANIFEST in expected
            or sorted(members) != [prefix + name for name in expected]
        ):
            raise ValueError("Git 提交、文件清单与源码归档不一致")
        checksums = {name: hashlib.sha256(z.read(prefix + name)).hexdigest() for name in expected}
        manifest = {"schema": SCHEMA, "revision": sha, "sha256": checksums}
        info = ZipInfo(prefix + MANIFEST, z.infolist()[0].date_time)
        info.external_attr = 0o100644 << 16
        z.writestr(info, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", compress_type=ZIP_DEFLATED)


def export(root: Path, out: Path, paths: list[Path], version: str) -> Path:
    """Archive from Git objects, never by copying a working directory."""
    if not (root / ".git").exists() or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("导出源码包需要 Git 检出与有效版本")
    sha = revision(root)
    base = f"dopgeo-{version}"
    dest = out / f"{base}-source.zip"
    out.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        raise FileExistsError(f"请先移走已有的源码包 {dest}")
    with TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch).resolve() / "src.zip"
        source_git(root, "archive", "--format=zip", f"--prefix={base}/", "-o", str(tmp), sha, timeout=120)
        stamp(tmp, base + "/", sha, paths)
        tmp.rename(dest)
    return dest
