import asyncio
import inspect
from datetime import datetime, timezone
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest

from meteo_client.models import MeteoRequest, MeteoResponse, StationInfo
from meteo_client.providers.open_meteo_data import OpenMeteoProvider


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 1, 2, tzinfo=timezone.utc)


def station(code="123", sensors=("LT", "N")):
    return StationInfo(id=code, provider="OpenMeteoData", x=11, y=46,
                       sensors=set(sensors))


def run_chunk(handler):
    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            return await provider._create_request_task("123", (START, END), "LT")
    return asyncio.run(run())


def test_chunk_success_and_query_parameters():
    def handler(request):
        assert request.url.params["station_code"] == "123"
        assert request.url.params["sensor_code"] == "LT"
        assert request.url.params["date_from"] == "202601010000"
        assert request.url.params["date_to"] == "202601020000"
        return httpx.Response(200, json=[{"DATE": "2026-01-01T01:00:00CET", "VALUE": 2.5}])

    result = run_chunk(handler)
    assert result.issues == []
    assert result.data.to_dict("records") == [{
        "DATE": "2026-01-01T01:00:00CET", "VALUE": 2.5,
        "sensor": "LT", "station_id": "123",
    }]


@pytest.mark.parametrize("payload,code,severity", [
    ([], "no_data", "warning"),
    ({}, "invalid_payload", "error"),
    ([{"DATE": "x"}], "invalid_payload", "error"),
    ([None], "invalid_payload", "error"),
])
def test_chunk_payload_issues_preserve_context(payload, code, severity):
    result = run_chunk(lambda request: httpx.Response(200, json=payload))
    assert result.data is None
    issue, = result.issues
    assert (issue.code, issue.severity) == (code, severity)
    assert (issue.station_id, issue.sensor, issue.start, issue.end) == (
        "123", "LT", START, END,
    )


def test_chunk_invalid_json():
    result = run_chunk(lambda request: httpx.Response(200, content=b"not json"))
    assert result.issues[0].code == "invalid_payload"


@pytest.mark.parametrize("status", [404, 429, 500])
def test_chunk_http_error(status):
    result = run_chunk(lambda request: httpx.Response(status))
    assert result.data is None
    assert result.issues[0].code == "http_error"
    assert result.issues[0].status_code == status


@pytest.mark.parametrize("exception,code", [
    (httpx.ReadTimeout, "timeout"), (httpx.ConnectError, "request_error"),
])
def test_chunk_transport_error(exception, code):
    def handler(request):
        raise exception("failed", request=request)
    result = run_chunk(handler)
    assert result.data is None
    assert result.issues[0].code == code


@pytest.mark.parametrize("exception", [RuntimeError, asyncio.CancelledError])
def test_chunk_does_not_swallow_bugs_or_cancellation(exception):
    def handler(request):
        raise exception("stop")
    with pytest.raises(exception):
        run_chunk(handler)


def test_chunk_requires_initialized_client():
    provider = OpenMeteoProvider(sleep_time=0)
    with pytest.raises(ValueError, match="Initialize client"):
        asyncio.run(provider._create_request_task("123", (START, END), "LT"))


def test_cached_sensor_union():
    provider = OpenMeteoProvider()
    provider.station_info = {"123": station(), "456": station("456", ("LF", "LT"))}
    assert asyncio.run(provider.get_sensors()) == {"LT", "LF", "N"}


@pytest.mark.parametrize("requested", [None, "123"])
def test_first_station_fetch_matches_cached_fetch(requested):
    def handler(request):
        if request.url.path.endswith("/stations"):
            return httpx.Response(200, json={"features": [
                {"properties": {"SCODE": code, "LONG": 11, "LAT": 46}}
                for code in ("123", "456")
            ]})
        return httpx.Response(200, json=[{"TYPE": "LT"}])

    async def run():
        provider = OpenMeteoProvider()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            first = await provider.get_station_info(requested)
            cached = await provider.get_station_info(requested)
            assert first == cached
            if requested is None:
                assert set(first) == {"123", "456"}
            else:
                assert first.id == requested
    asyncio.run(run())


def test_public_get_data_awaits_provider(monkeypatch):
    provider = OpenMeteoProvider()
    expected = object()
    mocked = AsyncMock(return_value=expected)
    monkeypatch.setattr(provider, "_get_data", mocked)
    result = asyncio.run(provider.get_data(["123"], START, END, sensors=["LT"]))
    if inspect.iscoroutine(result):
        result.close()
    assert result is expected
    mocked.assert_awaited_once()
    assert mocked.call_args.args[0].sensors == ["LT"]


@pytest.mark.parametrize("outcome", ["success", "empty", "error", "mixed"])
def test_get_data_returns_data_counts_and_flat_issues(outcome):
    sensors = ["LT", "N", "LF"] if outcome == "mixed" else ["LT"]

    def handler(request):
        sensor = request.url.params["sensor_code"]
        kind = {"LT": "success", "N": "empty", "LF": "error"}[sensor] if outcome == "mixed" else outcome
        if kind == "error":
            return httpx.Response(500)
        rows = [] if kind == "empty" else [
            {"DATE": "2026-01-01T01:00:00CET", "VALUE": 2.0}
        ]
        return httpx.Response(200, json=rows)

    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        provider.station_info = {"123": station(sensors=sensors)}
        request = MeteoRequest(station_ids=["123"], start=START, end=END, sensors=sensors)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            result = await provider._get_data(request)
        assert isinstance(result, MeteoResponse)
        assert isinstance(result.provider, str)
        assert result.provider == "OpenMeteoData"
        assert result.requests_total == len(sensors)
        assert result.requests_failed == int(outcome in {"error", "mixed"})
        assert result.requests_succeeded == result.requests_total - result.requests_failed
        assert all(hasattr(issue, "severity") for issue in result.issues)
        assert len(result.issues) == {"success": 0, "empty": 1, "error": 1, "mixed": 2}[outcome]
        assert isinstance(result.data, pd.DataFrame)
        assert "datetime" in result.data.columns
        assert result.data.empty == (outcome in {"empty", "error"})
    asyncio.run(run())


def test_transform_preserves_both_dst_occurrences_and_sorts():
    provider = OpenMeteoProvider()
    frame = pd.DataFrame({
        "DATE": ["2026-10-25T02:30:00CET", "2026-10-25T02:30:00CEST"],
        "VALUE": [2.0, 1.0], "station_id": ["123", "123"], "sensor": ["LT", "LT"],
    })
    result = provider._transform(frame, ZoneInfo("UTC"))
    assert list(result["datetime"]) == [
        pd.Timestamp("2026-10-25T00:30:00Z"),
        pd.Timestamp("2026-10-25T01:30:00Z"),
    ]
    assert list(result["value"]) == [1.0, 2.0]


@pytest.mark.parametrize("second_value", [2.0, 3.0])
def test_transform_preserves_identical_and_conflicting_duplicates(second_value):
    provider = OpenMeteoProvider()
    row = {"DATE": "2026-01-01T01:00:00CET", "VALUE": 2.0,
           "station_id": "123", "sensor": "LT"}
    result = provider._transform(pd.DataFrame([row, row | {"VALUE": second_value}]), ZoneInfo("UTC"))
    assert len(result) == 2
    assert sorted(result["value"]) == sorted([2.0, second_value])
    assert result.iloc[0]["datetime"] == pd.Timestamp("2026-01-01T00:00:00Z")


@pytest.mark.parametrize("value", [0, -1])
def test_rejects_nonpositive_concurrency(value):
    with pytest.raises(ValueError):
        OpenMeteoProvider(max_concurrent_requests=value)


def test_skipped_sensor_warning_is_returned_once():
    async def run():
        provider = OpenMeteoProvider(sleep_time=0, chunk_size_days=1)
        provider.station_info = {
            "123": station(sensors=("LT",)),
            "456": station("456", sensors=("N",)),
        }
        request = MeteoRequest(
            station_ids=["123"], start=START,
            end=datetime(2026, 1, 4, tzinfo=timezone.utc), sensors=["N"],
        )
        result = await provider._get_data(request)
        assert result.requests_total == 0
        assert result.requests_failed == 0
        assert result.data.empty
        issue, = result.issues
        assert issue.severity == "warning"
        assert (issue.station_id, issue.sensor) == ("123", "N")
    asyncio.run(run())


@pytest.mark.parametrize("cancel_parent", [False, True])
def test_get_data_cleans_up_pending_requests(monkeypatch, cancel_parent):
    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        provider.station_info = {"123": station(sensors=("LT", "N"))}
        started = asyncio.Event()
        stopped = asyncio.Event()
        children = []

        async def fake_fetch(station_id, date_range, sensor):
            children.append(asyncio.current_task())
            if sensor == "LT":
                await started.wait()
                raise RuntimeError("unexpected failure")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        if cancel_parent:
            async def waiting_fetch(station_id, date_range, sensor):
                children.append(asyncio.current_task())
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            monkeypatch.setattr(provider, "_create_request_task", waiting_fetch)
        else:
            monkeypatch.setattr(provider, "_create_request_task", fake_fetch)

        request = MeteoRequest(station_ids=["123"], start=START, end=END, sensors=["LT", "N"])
        parent = asyncio.create_task(provider._get_data(request))
        try:
            if cancel_parent:
                await asyncio.wait_for(started.wait(), timeout=2)
                parent.cancel()
            with pytest.raises(asyncio.CancelledError if cancel_parent else RuntimeError):
                await asyncio.wait_for(parent, timeout=2)
            assert stopped.is_set(), "Provider returned while a request was still running"
            assert all(child.done() for child in children)
        finally:
            parent.cancel()
            for child in children:
                child.cancel()
            await asyncio.gather(parent, *children, return_exceptions=True)
    asyncio.run(run())


def test_requests_are_bounded_by_concurrency():
    async def run():
        provider = OpenMeteoProvider(sleep_time=0, max_concurrent_requests=2)
        provider.station_info = {"123": station(sensors=("LT", "N", "LF"))}
        active = 0
        peak = 0

        async def handler(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
                return httpx.Response(200, json=[])
            finally:
                active -= 1

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            result = await provider.get_data(["123"], START, END)
        assert peak == 2
        assert result.requests_total == 3
        assert result.requests_succeeded == 3
    asyncio.run(run())


@pytest.mark.parametrize("date,value", [
    ("not a date", 1),
    (None, 1),
    ("2026-02-30T01:00:00CET", 1),
    ("2026-03-29T02:30:00CET", 1),
    ("2026-07-01T12:00:00CET", 1),
    ("2026-01-01T01:00:00CET", "not numeric"),
    ("2026-01-01T01:00:00CET", True),
    ("2026-01-01T01:00:00CET", "inf"),
])
def test_invalid_observation_returns_chunk_issue(date, value):
    result = run_chunk(lambda request: httpx.Response(
        200, json=[{"DATE": date, "VALUE": value}],
    ))
    assert result.data is None
    issue, = result.issues
    assert (issue.severity, issue.code) == ("error", "invalid_payload")


@pytest.mark.parametrize("value", [None, "2.5", 2.5])
def test_numeric_and_missing_values_are_supported(value):
    result = run_chunk(lambda request: httpx.Response(
        200, json=[{"DATE": "2026-01-01T01:00:00CET", "VALUE": value}],
    ))
    assert result.issues == []
    actual = result.data.iloc[0]["VALUE"]
    if value is None:
        assert pd.isna(actual)
    else:
        assert actual == 2.5


def test_invalid_chunk_does_not_discard_successful_data():
    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        provider.station_info = {"123": station()}

        def handler(request):
            date = "invalid" if request.url.params["sensor_code"] == "N" else "2026-01-01T01:00:00CET"
            return httpx.Response(200, json=[{"DATE": date, "VALUE": 2}])

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            response = await provider.get_data(["123"], START, END)
        assert response.requests_total == 2
        assert response.requests_failed == 1
        assert response.requests_succeeded == 1
        assert list(response.data["sensor"]) == ["LT"]
        assert response.issues[0].code == "invalid_payload"
    asyncio.run(run())


def test_unknown_station_metadata_raises_key_error():
    provider = OpenMeteoProvider()
    provider.station_info = {"123": station()}
    with pytest.raises(KeyError, match="missing"):
        asyncio.run(provider.get_station_info("missing"))


def test_provider_does_not_advertise_uniform_frequency():
    assert OpenMeteoProvider().freq is None


def test_example_can_be_imported_without_fetching():
    import runpy
    namespace = runpy.run_path("scripts/fetch_open_meteo.py")
    assert inspect.iscoroutinefunction(namespace["main"])

