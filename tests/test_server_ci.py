"""Server-only test summaries must distinguish expected exclusions from failed checks."""

from scripts.server_ci import totals


def test_cpu_matrix_counts_are_separate():
    assert totals("450 passed, 14 skipped, 35 deselected in 182.7s") == {
        "passed": 450, "skipped": 14, "deselected": 35, "failed": 0, "error": 0,
    }
    assert totals("no tests ran")["passed"] == 0
    broken = totals("2 failed, 1 error, 24 passed")
    assert (broken["failed"], broken["error"], broken["passed"]) == (2, 1, 24)
