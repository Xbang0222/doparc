"""One timezone-aware timestamp parser for media, command-line and configuration inputs."""

from __future__ import annotations

import re
from datetime import datetime

_ISO = re.compile(
    r"(?P<time>\d{4}-\d\d-\d\d[Tt ]\d\d:\d\d(?::\d\d(?:[.,]\d+)?)?)"
    r"(?P<zone>[Zz]|[+-](?:[01]\d|2[0-3]):?[0-5]\d)"
)


def utc_seconds(value: str | datetime) -> float:
    """Convert an absolute clock to Unix seconds independently of the host time zone."""
    if isinstance(value, datetime):
        stamp = value
    elif isinstance(value, str) and (match := _ISO.fullmatch(value)):
        text, zone = match["time"], match["zone"]
        # Python 3.10 accepts exactly 3 or 6 fractional digits. Later versions
        # truncate beyond microseconds. Normalise both forms before conversion.
        base, dot, digits = text.replace(",", ".").partition(".")
        if dot:
            base += "." + digits[:6].ljust(6, "0")
        offset = "+00:00" if zone in ("z", "Z") else zone[:3] + ":" + zone[-2:]
        stamp = datetime.fromisoformat(base + offset)
    else:
        raise ValueError("录制时间必须包含日期、时间和时区，如 2026-04-08T09:30:00-04:00 或 2026-04-08T13:30:00Z")
    if stamp.utcoffset() is None:
        raise ValueError("录制时间必须带时区，如 Z 或 +08:00")
    return stamp.timestamp()
