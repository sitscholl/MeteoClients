import asyncio
import json
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import httpx
import pandas as pd
import pytest

from meteo_client.providers.beratungsring import SBRMeteo

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 1, 2, tzinfo=timezone.utc)


def html(rows):
    return "let dataSetOnLoad = prepareDataset(" + json.dumps([rows]) + ");"


def observation(**changes):
    return {"stationId": "3", "x": START.timestamp(), "mg4": 2.5,
            "mg9": None, "rainStart": "2026-01-01 01", "unknown": "a,b:c"} | changes


def fetch(handler, sensors=None):
    async def run():
        provider = SBRMeteo("user", "password", sleep_time=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            return await provider.get_data(["3"], START, END, sensors=sensors)
    return asyncio.run(run())


def test_bundled_metadata_independent_of_working_directory(monkeypatch):
    monkeypatch.chdir(Path.cwd().parent)
    provider = SBRMeteo("user", "password")
    station = asyncio.run(provider.get_station_info("3"))
    assert station.id == "3"
    assert station.provider == "Beratungsring"
    assert station.sensors == asyncio.run(provider.get_sensors())
    assert "tair_2m" in station.sensors
    assert not {"Datum", "rain_start", "T2m"} & station.sensors


@pytest.mark.parametrize("sensors", [None, ["tair_2m"]])
def test_fetch_all_then_filter(sensors):
    def handler(request):
        assert request.url.params["graphType"] == "meteo"
        assert "sensor" not in request.url.params
        return httpx.Response(200, text=html([observation()]))
    response = fetch(handler, sensors)
    assert response.requests_failed == 0
    assert list(response.data.columns) == ["datetime", "station_id", "sensor", "value"]
    assert set(response.data.sensor) == set(sensors or ["tair_2m", "precipitation"])
    assert response.data.loc[response.data.sensor == "tair_2m", "value"].item() == 2.5
    assert str(response.data.datetime.dt.tz) == "UTC"


@pytest.mark.parametrize("rows", [
    [observation(x="invalid")], [observation(mg4="invalid")],
    [observation(mg4=float("inf"))], [observation(stationId="4")],
    [observation(x=None)], [observation(mg4=True)],
])
def test_invalid_chunk_reports_issue(rows):
    response = fetch(lambda request: httpx.Response(200, text=html(rows)))
    assert response.data.empty
    assert response.requests_failed == 1
    assert response.issues[0].code == "invalid_payload"
    assert response.issues[0].sensor is None


def test_empty_dataset_is_warning():
    response = fetch(lambda request: httpx.Response(200, text=html([])))
    assert response.data.empty
    assert str(response.data.datetime.dt.tz) == "UTC"
    assert response.requests_failed == 0
    assert response.issues[0].code == "no_data"


def test_http_error_preserves_context():
    response = fetch(lambda request: httpx.Response(503))
    issue, = response.issues
    assert issue.status_code == 503
    assert issue.station_id == "3"
    assert issue.sensor is None


def test_parser_handles_punctuation_and_rejects_non_json():
    provider = SBRMeteo("user", "password")
    assert provider._extract_data_from_text(html([observation()])) == [observation()]
    with pytest.raises(ValueError):
        provider._extract_data_from_text("let dataSetOnLoad = prepareDataset([[alert(1)]]);")


@pytest.mark.parametrize("failure", [ValueError("login failed"), asyncio.CancelledError()])
def test_login_failure_closes_client(monkeypatch, failure):
    provider = SBRMeteo("user", "password")
    client = AsyncMock()
    monkeypatch.setattr("meteo_client.providers.beratungsring.httpx.AsyncClient", lambda **kw: client)
    monkeypatch.setattr(provider, "_authenticate", AsyncMock(side_effect=failure))
    with pytest.raises(type(failure)):
        asyncio.run(provider.__aenter__())
    client.aclose.assert_awaited_once()
    assert provider._client is None


def test_invalid_chunk_preserves_other_station_data():
    async def run():
        provider = SBRMeteo("user", "password", sleep_time=0)
        def handler(request):
            station_id = request.url.params["web_page"].split("/")[-1]
            row = observation(stationId=station_id, mg4=2.5 if station_id == "3" else "bad")
            return httpx.Response(200, text=html([row]))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            result = await provider.get_data(["3", "4"], START, END)
        assert result.requests_failed == result.requests_succeeded == 1
        assert set(result.data.station_id) == {"3"}
    asyncio.run(run())


def test_transform_preserves_timestamps_and_duplicates():
    provider = SBRMeteo("user", "password")
    raw = provider._get_formatted_tbl([observation(x=START.timestamp() + 1)] * 2)
    result = provider._transform(raw, timezone.utc)
    assert len(result) == 4
    assert result.datetime.iloc[0] == pd.Timestamp(START) + pd.Timedelta(seconds=1)

