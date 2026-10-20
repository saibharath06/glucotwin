"""Timestamp parsing and normalisation.

Storage convention: naive datetimes representing UTC.
Timezone-aware input is converted to UTC. Naive input is ASSUMED to be UTC,
and this assumption is documented in docs/data_ingestion.md.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from glucotwin.config import FUTURE_TOLERANCE_MIN
from glucotwin.errors import DataValidationError, FutureTimestampError

DB_TS_FORMAT = "%Y-%m-%dT%H:%M:%S"
_SPACE_SEPARATED = re.compile(r"^\d{4}-\d{2}-\d{2} \d{1,2}:\d{2}")


def utc_now_naive() -> datetime:
    """Current time as a naive UTC datetime, truncated to whole seconds."""
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def to_naive_utc(value: datetime) -> datetime:
    """Convert an aware datetime to naive UTC. Naive input is returned unchanged."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def parse_timestamp(
    raw: object,
    *,
    now: datetime | None = None,
    future_tolerance_min: int = FUTURE_TOLERANCE_MIN,
) -> datetime:
    """Parse an ISO 8601 timestamp into a naive UTC datetime.

    Accepts 'YYYY-MM-DDTHH:MM[:SS]' and 'YYYY-MM-DD HH:MM[:SS]', with an optional
    offset or 'Z'. Date-only values are rejected because a CGM reading needs a time.
    """
    if raw is None:
        raise DataValidationError("timestamp is missing")
    text = str(raw).strip()
    if not text:
        raise DataValidationError("timestamp is blank")

    candidate = text
    if _SPACE_SEPARATED.match(text):
        candidate = text.replace(" ", "T", 1)
    if "T" not in candidate:
        raise DataValidationError(
            f"timestamp {text!r} has no time component; "
            "expected something like 2026-06-01T08:30:00"
        )
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise DataValidationError(
            f"unparseable timestamp {text!r}; expected ISO 8601 such as 2026-06-01T08:30:00"
        ) from exc

    naive = to_naive_utc(parsed).replace(microsecond=0)
    reference = to_naive_utc(now) if now is not None else utc_now_naive()
    if naive > reference + timedelta(minutes=future_tolerance_min):
        raise FutureTimestampError(f"timestamp {text!r} is in the future")
    return naive
