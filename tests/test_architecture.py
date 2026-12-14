"""Keep entry points dependent on the runtime, and experiments dependent on explicit packages."""

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            yield from (x.name for x in n.names)
        if isinstance(n, ast.ImportFrom):
            yield "." * n.level + (n.module or "")


def test_runtime_does_not_import_studies_or_interfaces():
    root = ROOT / "src" / "dopgeo"
    for path in root.rglob("*.py"):
        refs = {v.lstrip(".").removeprefix("dopgeo.").partition(".")[0] for v in imports(path)}
        assert not (refs & {"experiments", "scripts", "tests"}), path
        if path.name not in ("cli.py", "__main__.py") and not {"web", "commands"}.intersection(path.parts):
            assert not (refs & {"flask", "waitress", "web", "commands", "cli"}), path
        if "retrieval" in path.parts:
            assert not (refs & {"api", "analyze", "web"}), path


def test_cuda_tuning_has_a_portable_default():
    from dopgeo.retrieval.cuda import unroll_factor

    assert unroll_factor("80") == 16
    assert unroll_factor("89") == 8
    assert unroll_factor("101") == 4


def test_all_study_imports_are_qualified():
    files = list((ROOT / "experiments").rglob("*.py"))
    local = {p.stem for p in files} | {"rank_worker"}
    for path in files:
        assert (path.parent / "__init__.py").exists()
        assert not {x for x in imports(path) if x.partition(".")[0] in local}, path
        assert "sys.path." not in path.read_text(encoding="utf-8")


def test_research_can_import_from_other_directory_without_optional_gpu(tmp_path):
    # A wrong import of a short name must not silently succeed because pytest set up a path.
    for name in ("cache", "rank_worker", "grade", "common", "prepare", "predict", "catalog", "cupy"):
        (tmp_path / (name + ".py")).write_text("raise RuntimeError('ambiguous import')")
    code = """
import importlib, pathlib, sys
root=pathlib.Path(sys.argv[1])
studies=sorted('.'.join(p.relative_to(root).with_suffix('').parts)
    for directory in ('experiments', 'scripts')
    for p in (root/directory).rglob('*.py') if not p.stem.startswith('__'))
assert studies
for mod in studies:
    importlib.import_module(mod)
assert 'cupy' not in sys.modules
assert 'flask' not in sys.modules
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (ROOT, ROOT / "src"))))
    subprocess.run([sys.executable, "-c", code, str(ROOT)], env=env, cwd=tmp_path, check=True, timeout=75)


def test_help_and_version_require_only_stdlib(tmp_path):
    # -S excludes site-packages, including optional Flask, CuPy and all numerical libraries.
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    for args in (["--version"], ["--help"], ["analyze", "--help"], ["prepare", "--help"]):
        proc = subprocess.run(
            [sys.executable, "-S", "-m", "dopgeo", *args],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
        )
        assert proc.returncode == 0, proc.stderr
        assert "dopgeo" in proc.stdout
