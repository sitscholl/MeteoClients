from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from pydantic import ValidationError

from meteo_client.models import MeteoRequest, RequestIssue, StationInfo


def make_request(**overrides):
    values = dict(
        station_ids=["123"],
        start="2026-01-01T00:00:00+01:00",
        end="2026-01-02T00:00:00+01:00",
    )
    return MeteoRequest(**(values | overrides))


@pytest.mark.parametrize("field", ["start", "end"])
@pytest.mark.parametrize("value", [None, "NaT", "invalid", "2026-01-01", datetime(2026, 1, 1)])
def test_rejects_missing_invalid_or_naive_dates(field, value):
    with pytest.raises(ValidationError):
        make_request(**{field: value})


@pytest.mark.parametrize("overrides", [
    {"station_ids": []}, {"station_ids": [" "]},
    {"sensors": []}, {"sensors": [""]}, {"unexpected": True},
])
def test_rejects_invalid_identifiers_and_extra_fields(overrides):
    with pytest.raises(ValidationError):
        make_request(**overrides)


def test_normalizes_identifiers_and_preserves_aware_dates():
    result = make_request(station_ids=[" 123 "], sensors=[" LT "])
    assert result.station_ids == ["123"]
    assert result.sensors == ["LT"]
    assert isinstance(result.start, datetime)
    assert result.start.utcoffset().total_seconds() == 3600


def test_sensors_default_to_all():
    assert make_request().sensors is None


def test_rejects_reversed_dates():
    with pytest.raises(ValidationError):
        make_request(end="2025-01-01T00:00:00+01:00")


def test_rejects_zero_length_interval():
    with pytest.raises(ValidationError):
        make_request(end="2026-01-01T00:00:00+01:00")


@pytest.mark.parametrize("start", [
    datetime(2026, 1, 1, tzinfo=timezone.utc),
    datetime(2026, 1, 1, tzinfo=ZoneInfo("Europe/Rome")),
    "2026-01-01T00:00:00+05:30",
])
def test_output_timezone_preserves_start_timezone(start):
    request = make_request(start=start)
    assert request.tz == request.start.tzinfo


def test_accepts_interval_crossing_dst():
    request = make_request(
        start=pd.Timestamp("2026-03-28", tz="Europe/Rome"),
        end=pd.Timestamp("2026-03-30", tz="Europe/Rome"),
    )
    assert request.start < request.end


def test_orders_ambiguous_times_by_instant():
    zone = ZoneInfo("Europe/Rome")
    # 02:45 before the clock rollback precedes 02:15 after it.
    request = make_request(
        start=datetime(2026, 10, 25, 2, 45, tzinfo=zone, fold=0),
        end=datetime(2026, 10, 25, 2, 15, tzinfo=zone, fold=1),
    )
    assert request.start.timestamp() < request.end.timestamp()


def test_rejects_reversed_instants_during_clock_rollback():
    zone = ZoneInfo("Europe/Rome")
    with pytest.raises(ValidationError):
        make_request(
            start=datetime(2026, 10, 25, 2, 15, tzinfo=zone, fold=1),
            end=datetime(2026, 10, 25, 2, 45, tzinfo=zone, fold=0),
        )


def test_station_sensors_can_be_used_repeatedly():
    station = StationInfo(
        id="123", provider="OpenMeteoData", x=11, y=46, sensors=["LT", "N"],
    )
    assert station.name is None
    assert station.elevation is None
    assert set(station.sensors) == {"LT", "N"}
    assert set(station.sensors) == {"LT", "N"}


def test_request_issue_is_immutable():
    from dataclasses import FrozenInstanceError

    request = make_request()
    issue = RequestIssue("warning", "no_data", "Empty", "123", "LT",
                         request.start, request.end)
    with pytest.raises(FrozenInstanceError):
        issue.message = "changed"
