"""A denylist complements the explicit artifact allowlist. It cannot replace review."""

from pathlib import Path

import pytest

from scripts.check_tree import inspect_file


@pytest.mark.parametrize("name", ["t.M4A", "credentials.json", "native/target/lib", "runs/a.txt", "export.zip"])
def test_generated_and_private_files_are_rejected(name, tmp_path):
    assert list(inspect_file(Path(name), set(), tmp_path))


def test_docs_links_are_checked_against_the_index(tmp_path):
    guide = Path("readme.md")
    target = Path("操作.md")
    (tmp_path / guide).write_text("[A](操作.md#step) [B](https://example.org/) [C](#ok)")
    (tmp_path / target).touch()
    assert len(list(inspect_file(guide, set(), tmp_path))) == 1
    assert not list(inspect_file(guide, {target}, tmp_path))


def test_nested_result_and_absolute_path_rejected(tmp_path):
    path = Path("results/r.json")
    (tmp_path / "results").mkdir()
    (tmp_path / path).write_text('[{"ref":{"LAT":0},"path":"/' + 'Users/me/private"}]')
    issues = list(inspect_file(path, {path}, tmp_path))
    assert len(issues) == 2


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("results/a.csv", "sample,ref_lat,ref_lon\n1,0,0\n"),
        ("results/a.json", '{"ref":{"best_icao2":"private"}}'),
        ("example.ipynb", '{"cells":[{"outputs":[{"data":"private"}]}]}'),
        ("example.ipynb", '{"cells":[{"attachments":{"raw":{}}}]}'),
        ("example.ipynb", '{"cells":[{"execution_count":1}]}'),
    ],
)
def test_derived_private_fields_and_executed_notebooks_are_rejected(name, text, tmp_path):
    path = Path(name)
    (tmp_path / path).parent.mkdir(exist_ok=True)
    (tmp_path / path).write_text(text)
    assert list(inspect_file(path, {path}, tmp_path))

def test_only_the_root_source_manifest_is_reserved(tmp_path):
    item = Path("results/regional/source.json")
    (tmp_path / item).parent.mkdir(parents=True)
    (tmp_path / item).write_text("{}")
    assert not list(inspect_file(item, {item}, tmp_path))
    assert list(inspect_file(Path("SOURCE.json"), set(), tmp_path))
