import asyncio
import json
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import httpx
import pandas as pd
import pytest

from meteo_client.providers.beratungsring import SBRProvider

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 1, 2, tzinfo=timezone.utc)


def html(rows):
    return "let dataSetOnLoad = prepareDataset(" + json.dumps([rows]) + ");"


def observation(**changes):
    return {"stationId": "3", "x": START.timestamp(), "mg4": 2.5,
            "mg9": None, "rainStart": "2026-01-01 01", "unknown": "a,b:c"} | changes


def fetch(handler, sensors=None):
    async def run():
        provider = SBRProvider("user", "password", sleep_time=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            return await provider.get_data(["3"], START, END, sensors=sensors)
    return asyncio.run(run())


def test_bundled_metadata_independent_of_working_directory(monkeypatch):
    monkeypatch.chdir(Path.cwd().parent)
    provider = SBRProvider("user", "password")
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
    provider = SBRProvider("user", "password")
    assert provider._extract_data_from_text(html([observation()])) == [observation()]
    with pytest.raises(ValueError):
        provider._extract_data_from_text("let dataSetOnLoad = prepareDataset([[alert(1)]]);")


@pytest.mark.parametrize("failure", [ValueError("login failed"), asyncio.CancelledError()])
def test_login_failure_closes_client(monkeypatch, failure):
    provider = SBRProvider("user", "password")
    client = AsyncMock()
    monkeypatch.setattr("meteo_client.providers.beratungsring.httpx.AsyncClient", lambda **kw: client)
    monkeypatch.setattr(provider, "_authenticate", AsyncMock(side_effect=failure))
    with pytest.raises(type(failure)):
        asyncio.run(provider.__aenter__())
    client.aclose.assert_awaited_once()
    assert provider._client is None


def test_invalid_chunk_preserves_other_station_data():
    async def run():
        provider = SBRProvider("user", "password", sleep_time=0)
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
    provider = SBRProvider("user", "password")
    raw = provider._get_formatted_tbl([observation(x=START.timestamp() + 1)] * 2)
    result = provider._transform(raw, timezone.utc)
    assert len(result) == 4
    assert result.datetime.iloc[0] == pd.Timestamp(START) + pd.Timedelta(seconds=1)



@pytest.mark.parametrize("accepted", [True, False])
def test_sso_login_flow(monkeypatch, accepted):
    from urllib.parse import parse_qs

    def handler(request):
        if request.url.host == "www3.beratungsring.org":
            if "weather_session=ok" in request.headers.get("cookie", ""):
                return httpx.Response(200, text=html([observation()]))
            return httpx.Response(302, headers={"location": "https://login.beratungsring.org/sso/ticket"})
        if request.url.path == "/sso/ticket":
            return httpx.Response(302, headers={"location": "/login", "set-cookie": "sso_session=ok; Path=/"})
        if request.url.path == "/login":
            return httpx.Response(200, text=(
                '<form action="/auth/login" method="post">'
                '<input type="hidden" name="csrf_token" value="test-csrf">'
                '<input type="hidden" name="u[send]" value="1"></form>'
            ))
        assert request.url.path == "/auth/login"
        assert "sso_session=ok" in request.headers["cookie"]
        fields = parse_qs(request.content.decode())
        assert fields["csrf_token"] == ["test-csrf"]
        assert fields["u[send]"] == ["1"]
        assert fields["username"] == ["user"]
        assert fields["password"] == ["password"]
        if not accepted:
            return httpx.Response(302, headers={"location": "/login"})
        return httpx.Response(302, headers={
            "location": "https://www3.beratungsring.org/wetterstationen-custom",
            "set-cookie": "weather_session=ok; Domain=.beratungsring.org; Path=/",
        })

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "meteo_client.providers.beratungsring.httpx.AsyncClient",
        lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw),
    )
    async def run():
        provider = SBRProvider("user", "password", sleep_time=0)
        if not accepted:
            with pytest.raises(ValueError, match="login failed"):
                await provider.__aenter__()
            assert provider._client is None
            return
        async with provider:
            result = await provider.get_data(["3"], START, END)
            assert result.requests_failed == 0
            assert not result.data.empty
    asyncio.run(run())


def test_weather_redirect_to_login_reports_authentication_failure():
    def handler(request):
        if request.url.host == "www3.beratungsring.org":
            return httpx.Response(302, headers={"location": "https://login.beratungsring.org/login"})
        return httpx.Response(200, text="<form>Login</form>")
    result = fetch(handler)
    assert result.requests_failed == 1
    assert result.issues[0].code == "authentication_error"


def test_missing_csrf_token_rejects_login_without_posting():
    async def run():
        def handler(request):
            assert request.method == "GET"
            if request.url.host == "www3.beratungsring.org":
                return httpx.Response(302, headers={"location": "https://login.beratungsring.org/login"})
            return httpx.Response(200, text='<form action="/auth/login"></form>')
        provider = SBRProvider("user", "password")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider._client = client
            with pytest.raises(ValueError, match="CSRF"):
                await provider._authenticate()
    asyncio.run(run())


def test_all_supported_sensors_have_five_minute_frequency():
    provider = SBRProvider("user", "password")
    sensors = asyncio.run(provider.get_sensors())
    assert sensors
    for sensor in sensors:
        assert provider.freq(sensor) == "5min"


@pytest.mark.parametrize("sensor", ["T2m", "Nied.", "unknown", "", "datetime"])
def test_frequency_rejects_nonstandard_sensor_names(sensor):
    provider = SBRProvider("user", "password")
    with pytest.raises(ValueError, match="Unknown sensor"):
        provider.freq(sensor)


def test_shared_cookies_rotate_across_providers(monkeypatch):
    from http.cookiejar import CookieJar

    jar = CookieJar()
    httpx.Cookies(jar).set("weather_session", "original", domain="www3.beratungsring.org")
    seen = []

    def handler(request):
        assert request.method == "GET"
        seen.append(request.headers.get("cookie", ""))
        return httpx.Response(200, text=html([observation()]), headers={
            "set-cookie": "weather_session=rotated; Path=/; Secure",
        })

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "meteo_client.providers.beratungsring.httpx.AsyncClient",
        lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw),
    )

    async def run():
        for _ in range(2):
            provider = SBRProvider(cookies=jar, sleep_time=0)
            async with provider:
                result = await provider.get_data(["3"], START, END)
                assert result.requests_failed == 0
            assert provider._client is None
        assert "weather_session=original" in seen[0]
        assert all("weather_session=rotated" in cookie for cookie in seen[1:])
        assert httpx.Cookies(jar).get("weather_session") == "rotated"

    asyncio.run(run())


def test_cookie_only_expired_session_never_posts(monkeypatch):
    def handler(request):
        assert request.method == "GET"
        if request.url.host == "www3.beratungsring.org":
            return httpx.Response(302, headers={
                "location": "https://login.beratungsring.org/login",
            })
        return httpx.Response(200)

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "meteo_client.providers.beratungsring.httpx.AsyncClient",
        lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw),
    )
    provider = SBRProvider(cookies=httpx.Cookies())
    with pytest.raises(ValueError, match="cookies are missing, expired or rejected"):
        asyncio.run(provider.__aenter__())
    assert provider._client is None


def test_device_limit_error_is_explicit(monkeypatch):
    def handler(request):
        if request.url.host == "www3.beratungsring.org":
            return httpx.Response(302, headers={
                "location": "https://login.beratungsring.org/login",
            })
        if request.method == "POST":
            return httpx.Response(302, headers={
                "location": "/login?error_type=device_limit_reached&username=private",
            })
        return httpx.Response(200, text=(
            '<form action="/auth/login">'
            '<input type="hidden" name="csrf_token" value="token"></form>'
        ))

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "meteo_client.providers.beratungsring.httpx.AsyncClient",
        lambda **kw: original_client(transport=httpx.MockTransport(handler), **kw),
    )
    provider = SBRProvider("user", "password")
    with pytest.raises(ValueError, match="device_limit_reached") as error:
        asyncio.run(provider.__aenter__())
    assert "private" not in str(error.value)
    assert provider._client is None


@pytest.mark.parametrize("kwargs", [{"username": "user"}, {"password": "password"}])
def test_credentials_must_be_paired(kwargs):
    with pytest.raises(ValueError, match="both username and password"):
        SBRProvider(**kwargs)
