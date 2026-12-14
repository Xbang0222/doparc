"""Small synthetic fixtures for standalone replication tools."""

import json
import subprocess
import sys

import pytest

from scripts.robustness import reference
from scripts.summarize_cluster import verify


def test_reference_is_separate_from_results(tmp_path):
    file = tmp_path / "reference.json"
    key = dict(icao1="one", icao2="two", best_lat=0, best_lon=0)
    file.write_text(json.dumps(dict(key, extra="drop")))
    assert reference(file) == key
    for value in ({}, dict(key, icao1="two"), dict(key, best_lat=91), dict(key, best_lon="w")):
        file.write_text(json.dumps(value))
        with pytest.raises(ValueError):
            reference(file)


def test_verified_digests_are_explicitly_weaker_than_raw_results(tmp_path):
    spec = dict(profile="v1", first=1, last=1, modes=["utc", "control"])
    events = [dict(mode=mode, pair=1, worker="a", recovered=False, digest="1" * 64) for mode in spec["modes"]]
    signatures = {f"{row['mode']}/01.json": row["digest"] for row in events}
    timing = dict(
        state="complete",
        done=2,
        total=2,
        reused=0,
        events=events,
        retries=0,
        elapsed_s=1,
        nodes={"a": dict(complete=2, device="CPU", offline=False)},
    )
    (tmp_path / "batch.json").write_text(json.dumps(dict(inputs="batch", code="test", spec=spec)))
    (tmp_path / "timing.json").write_text(json.dumps(timing))
    (tmp_path / "signatures.json").write_text(json.dumps(signatures))
    with pytest.raises(FileNotFoundError):
        verify(tmp_path, signatures, "batch")
    assert verify(tmp_path, signatures, "batch", manifests_only=True)["verification"] == "sealed_digests"
    signatures["control/01.json"] = "2" * 64
    with pytest.raises(ValueError, match="摘要"):
        verify(tmp_path, signatures, "batch", manifests_only=True)


@pytest.mark.parametrize("name", ["calib_band", "calib_report", "bench_pitch", "bench_batches", "summarize_cluster"])
def test_study_tools_explain_inputs_without_reading_a_dataset(name):
    proc = subprocess.run(
        [sys.executable, "-m", f"scripts.{name}", "--help"], capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    assert "--help" in proc.stdout
