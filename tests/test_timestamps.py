from datetime import datetime

import pytest

from glucotwin.errors import DataValidationError, FutureTimestampError
from glucotwin.timeutils import parse_timestamp

NOW = datetime(2026, 6, 30, 12, 0, 0)


def test_iso_with_t_separator():
    assert parse_timestamp("2026-06-01T08:30:00", now=NOW) == datetime(2026, 6, 1, 8, 30, 0)


def test_space_separator_without_seconds():
    assert parse_timestamp("2026-06-01 08:30", now=NOW) == datetime(2026, 6, 1, 8, 30, 0)


def test_zulu_suffix_is_utc():
    assert parse_timestamp("2026-06-01T08:30:00Z", now=NOW) == datetime(2026, 6, 1, 8, 30, 0)


def test_offset_is_converted_to_utc():
    assert parse_timestamp("2026-06-01T14:00:00+05:30", now=NOW) == datetime(2026, 6, 1, 8, 30, 0)


def test_naive_input_is_assumed_utc_and_returned_naive():
    result = parse_timestamp("2026-06-01T08:30:00", now=NOW)
    assert result.tzinfo is None


@pytest.mark.parametrize("bad", ["2026-06-01", "not a date", "2026-13-45T10:00:00", "", "   "])
def test_unparseable_or_timeless_values_are_rejected(bad):
    with pytest.raises(DataValidationError):
        parse_timestamp(bad, now=NOW)


def test_missing_value_is_rejected():
    with pytest.raises(DataValidationError):
        parse_timestamp(None, now=NOW)


def test_future_timestamp_is_rejected():
    with pytest.raises(FutureTimestampError):
        parse_timestamp("2026-07-15T08:00:00", now=NOW)


def test_small_clock_skew_within_tolerance_is_accepted():
    assert parse_timestamp("2026-06-30T12:03:00", now=NOW) == datetime(2026, 6, 30, 12, 3, 0)
