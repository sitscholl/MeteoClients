import asyncio
import inspect
import logging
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


def station(code="123", sensors=("tair_2m", "precipitation")):
    return StationInfo(id=code, provider="OpenMeteoData", x=11, y=46,
                       sensors=set(sensors))


def run_chunk(handler):
    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            return await provider._create_request_task("123", (START, END), "tair_2m")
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
        "sensor": "tair_2m", "station_id": "123",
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
        "123", "tair_2m", START, END,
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
        asyncio.run(provider._create_request_task("123", (START, END), "tair_2m"))


def test_cached_sensor_union():
    provider = OpenMeteoProvider()
    provider.station_info = {"123": station(), "456": station("456", ("relative_humidity", "tair_2m"))}
    assert asyncio.run(provider.get_sensors()) == {"tair_2m", "relative_humidity", "precipitation"}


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
    result = asyncio.run(provider.get_data(["123"], START, END, sensors=["tair_2m"]))
    if inspect.iscoroutine(result):
        result.close()
    assert result is expected
    mocked.assert_awaited_once()
    assert mocked.call_args.args[0].sensors == ["tair_2m"]


@pytest.mark.parametrize("outcome", ["success", "empty", "error", "mixed"])
def test_get_data_returns_data_counts_and_flat_issues(outcome):
    sensors = ["tair_2m", "precipitation", "relative_humidity"] if outcome == "mixed" else ["tair_2m"]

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
        "VALUE": [2.0, 1.0], "station_id": ["123", "123"], "sensor": ["tair_2m", "tair_2m"],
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
           "station_id": "123", "sensor": "tair_2m"}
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
            "123": station(sensors=("tair_2m",)),
            "456": station("456", sensors=("precipitation",)),
        }
        request = MeteoRequest(
            station_ids=["123"], start=START,
            end=datetime(2026, 1, 4, tzinfo=timezone.utc), sensors=["precipitation"],
        )
        result = await provider._get_data(request)
        assert result.requests_total == 0
        assert result.requests_failed == 0
        assert result.data.empty
        issue, = result.issues
        assert issue.severity == "warning"
        assert (issue.station_id, issue.sensor) == ("123", "precipitation")
    asyncio.run(run())


@pytest.mark.parametrize("cancel_parent", [False, True])
def test_get_data_cleans_up_pending_requests(monkeypatch, cancel_parent):
    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        provider.station_info = {"123": station(sensors=("tair_2m", "precipitation"))}
        started = asyncio.Event()
        stopped = asyncio.Event()
        children = []

        async def fake_fetch(station_id, date_range, sensor):
            children.append(asyncio.current_task())
            if sensor == "tair_2m":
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

        request = MeteoRequest(station_ids=["123"], start=START, end=END, sensors=["tair_2m", "precipitation"])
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
        provider.station_info = {"123": station(sensors=("tair_2m", "precipitation", "relative_humidity"))}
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
        assert list(response.data["sensor"]) == ["tair_2m"]
        assert response.issues[0].code == "invalid_payload"
    asyncio.run(run())


def test_unknown_station_metadata_raises_key_error():
    provider = OpenMeteoProvider()
    provider.station_info = {"123": station()}
    with pytest.raises(KeyError, match="missing"):
        asyncio.run(provider.get_station_info("missing"))


@pytest.mark.parametrize("sensor,expected", [
    ("precipitation", "5min"),
    ("tair_2m", "10min"),
    ("relative_humidity", "10min"),
    ("wind_speed", "10min"),
    ("wind_direction", "10min"),
    ("wind_gust", "10min"),
    ("air_pressure", "10min"),
    ("sun_duration", "10min"),
    ("solar_radiation", "10min"),
    ("snow_height", "10min"),
    ("water_level", "10min"),
    ("discharge", "10min"),
])
def test_sensor_frequency(sensor, expected):
    assert OpenMeteoProvider().freq(sensor) == expected


@pytest.mark.parametrize("sensor", ["N", "LT", "unknown", "", "datetime"])
def test_frequency_rejects_nonstandard_sensor_names(sensor):
    with pytest.raises(ValueError, match="Unknown sensor"):
        OpenMeteoProvider().freq(sensor)


def test_example_can_be_imported_without_fetching():
    import runpy
    namespace = runpy.run_path("scripts/fetch_open_meteo.py")
    assert inspect.iscoroutinefunction(namespace["main"])


@pytest.mark.parametrize("sensors", [None, ["tair_2m"]])
def test_standardized_names_from_metadata_through_public_request(sensors, caplog):
    caplog.set_level(logging.DEBUG, logger="meteo_client.providers.open_meteo_data")
    sent_codes = []

    def handler(request):
        if request.url.path.endswith("/stations"):
            return httpx.Response(200, json={"features": [
                {"properties": {"SCODE": "123", "LONG": 11, "LAT": 46}}
            ]})
        if request.url.path.endswith("/sensors"):
            return httpx.Response(200, json=[
                {"TYPE": "LT"}, {"TYPE": "WG.BOE"}, {"TYPE": "UNKNOWN"},
            ])
        code = request.url.params["sensor_code"]
        sent_codes.append(code)
        if code == "WG.BOE":
            return httpx.Response(500)
        assert code == "LT"
        return httpx.Response(200, json=[
            {"DATE": "2026-01-01T01:00:00CET", "VALUE": 2.5},
        ])

    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            assert await provider.get_sensors() == {"tair_2m", "wind_gust"}
            assert (await provider.get_station_info("123")).sensors == {"tair_2m", "wind_gust"}
            response = await provider.get_data(["123"], START, END, sensors=sensors)
        assert response.request.sensors == sensors
        assert response.data["sensor"].tolist() == ["tair_2m"]
        assert response.data["value"].tolist() == [2.5]
        if sensors is None:
            assert set(sent_codes) == {"LT", "WG.BOE"}
            assert response.requests_total == 2
            assert response.requests_failed == 1
            issue, = response.issues
            assert (issue.sensor, issue.code) == ("wind_gust", "http_error")
        else:
            assert sent_codes == ["LT"]
            assert response.requests_total == 1
            assert response.issues == []

    asyncio.run(run())
    assert "UNKNOWN" in caplog.text
    assert "Ignoring unsupported sensor codes for station 123" in caplog.text


@pytest.mark.parametrize("sensor", ["LT", "UNKNOWN"])
def test_public_request_rejects_native_and_unknown_sensor_names(sensor):
    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        provider.station_info = {"123": station()}
        with pytest.raises(ValueError, match="Invalid sensors"):
            await provider.get_data(["123"], START, END, sensors=[sensor])
    asyncio.run(run())


def test_station_with_only_unsupported_sensors_returns_empty_data(caplog):
    caplog.set_level(logging.DEBUG, logger="meteo_client.providers.open_meteo_data")
    def handler(request):
        if request.url.path.endswith("/stations"):
            return httpx.Response(200, json={"features": [
                {"properties": {"SCODE": "123", "LONG": 11, "LAT": 46}}
            ]})
        assert request.url.path.endswith("/sensors")
        return httpx.Response(200, json=[{"TYPE": "UNKNOWN"}])

    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            assert await provider.get_sensors() == set()
            response = await provider.get_data(["123"], START, END)
        assert response.data.empty
        assert response.requests_total == 0
        assert response.issues == []
    asyncio.run(run())
    assert "UNKNOWN" in caplog.text


@pytest.mark.parametrize("sensors", [None, ["tair_2m"]])
def test_data_fetch_loads_only_selected_station_metadata_and_reuses_cache(sensors, caplog):
    calls = []

    def handler(request):
        calls.append((request.url.path.rsplit("/", 1)[-1], dict(request.url.params)))
        if request.url.path.endswith("/stations"):
            return httpx.Response(200, json={"features": [
                {"properties": {"SCODE": code, "LONG": 11, "LAT": 46}}
                for code in ("123", "456")
            ]})
        if request.url.path.endswith("/sensors"):
            return httpx.Response(200, json=[
                {"TYPE": "LT"}, {"TYPE": "UNKNOWN"},
            ])
        assert request.url.params["station_code"] == "123"
        assert request.url.params["sensor_code"] == "LT"
        return httpx.Response(200, json=[
            {"DATE": "2026-01-01T01:00:00CET", "VALUE": 2.5},
        ])

    async def run():
        provider = OpenMeteoProvider(sleep_time=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            assert await provider.get_station_codes() == ["123", "456"]
            assert [path for path, _ in calls] == ["stations"]
            for _ in range(2):
                response = await provider.get_data(["123"], START, END, sensors=sensors)
                assert response.data["sensor"].tolist() == ["tair_2m"]
            assert [params["station_code"] for path, params in calls if path == "sensors"] == ["123"]
            assert sum(path == "stations" for path, _ in calls) == 1
            assert "Ignoring unsupported" not in caplog.text
            # Explicit global discovery completes the partial cache.
            assert set(await provider.get_station_info()) == {"123", "456"}
            assert await provider.get_sensors() == {"tair_2m"}
            assert [params["station_code"] for path, params in calls if path == "sensors"] == ["123", "456"]
    asyncio.run(run())


def test_concurrent_station_metadata_requests_share_cache():
    calls = []

    async def handler(request):
        calls.append(request.url.path.rsplit("/", 1)[-1])
        await asyncio.sleep(0)
        if request.url.path.endswith("/stations"):
            return httpx.Response(200, json={"features": [
                {"properties": {"SCODE": "123", "LONG": 11, "LAT": 46}}
            ]})
        return httpx.Response(200, json=[{"TYPE": "LT"}])

    async def run():
        provider = OpenMeteoProvider()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            first, second = await asyncio.gather(
                provider.get_station_info("123"), provider.get_station_info("123"),
            )
            assert first == second
            with pytest.raises(KeyError, match="missing"):
                await provider.get_station_info("missing")
        assert calls == ["stations", "sensors"]
    asyncio.run(run())
