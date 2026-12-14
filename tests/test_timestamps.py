"""Every analysis mode must use the same absolute clocks on every Python version."""

from datetime import datetime, timezone

import pytest

from dopgeo.joint_run import utc_seconds as joint_time
from dopgeo.pipeline import _utc
from dopgeo.timestamps import utc_seconds


@pytest.mark.parametrize("parse", [utc_seconds, _utc, joint_time])
def test_host_independent_epochs(parse):
    epoch = parse("2024-09-09T15:49:46Z")
    assert epoch == parse("2024-09-09T11:49:46-04:00") == parse("2024-09-09 23:49:46+0800")
    assert parse("2024-09-09T15:49:46.12Z") == parse("2024-09-09T15:49:46.120000987+00:00")
    assert parse("2024-09-09T15:49z") == parse(datetime(2024, 9, 9, 15, 49, tzinfo=timezone.utc))
    for bad in ("2024-09-09T11:49:46", "2024-09-09T11:49:46-04:63", None, datetime(2024, 9, 9)):
        with pytest.raises(ValueError, match="时区"):
            parse(bad)
