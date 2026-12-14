import asyncio
import datetime
import json
import logging
import re
from datetime import tzinfo
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from importlib.resources import files
from itertools import product
from typing import ClassVar
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
from pandera.errors import ParserError, SchemaError, SchemaErrors

from ..models import (
    MeteoRequest,
    MeteoResponse,
    RequestIssue,
    StationInfo,
    empty_output_data,
    output_data_schema,
)
from ..utils import split_dates
from .base import MeteoProvider
from .config import sbr_colmap
from .types import ChunkResult

logger = logging.getLogger(__name__)

_RETURN_TIMEZONE = ZoneInfo('Europe/Rome')
_REQUEST_FREQ = "5min"

# ['datetime', 'create_time', 'tair_2m', 'tsoil_25cm', 'precipitation',
#        'wind_speed', 'wind_gust', 'relative_humidity', 'irrigation',
#        'tdry_60cm', 'twet_60cm', 'mg22', 'mg23', 'station_id', 'Ausf.']
SBR_RENAME = {
        "Datum": "datetime",
        "T2m": "tair_2m",
        "TB -25cm": "tsoil_25cm",
        "Tt": "tdry_60cm",
        "Tf": "twet_60cm",
        "RL": "relative_humidity",
        "Wind": "wind_speed",
        "Wg  max": "wind_gust",
        "Nied.": "precipitation",
        "Ber.": "irrigation",
        "Bn": "leaf_wetness",
        "BMp": "millsperiode_start",
}

class _SSOLoginForm(HTMLParser):
    """Read hidden fields only from the known SBR authentication form."""

    def __init__(self):
        super().__init__()
        self.in_login_form = False
        self.found = False
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            self.in_login_form = attrs.get("action") in {
                "/auth/login", "https://login.beratungsring.org/auth/login"
            }
            self.found |= self.in_login_form
        elif tag == "input" and self.in_login_form:
            if attrs.get("type", "").lower() == "hidden" and attrs.get("name"):
                self.fields[attrs["name"]] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.in_login_form = False


class SBRProvider(MeteoProvider):
    """
    A class to interact with the SBR (Beratungsring) website for retrieving weather station data.
    Handles login, session management, and data extraction.
    """

    base_url = "https://www3.beratungsring.org"
    login_url = "https://login.beratungsring.org/auth/login"
    timeseries_url = base_url + "/wetterstationen-custom"
    user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"

    ##Possible values for certain columns. May change over time, add new values here
    _DATUM_COLNAMES: ClassVar = ['Datum', 'measurementTime']
    _CREATED_COLNAMES: ClassVar = ['create_time', 'createdAt']
    _STATION_ID_COLNAMES: ClassVar = ['station_id', 'stationId']
    _DROP_COLUMNS: ClassVar = ['mg20', 'mg28', 'create_time', 'Ausf.'] #these columns will be dropped from dataframe. Use original names before applying SBR_rename

    def __init__(
        self, 
        username: str | None = None,
        password: str | None = None,
        chunk_size_days: int = 7, 
        timeout: int = 60, 
        max_concurrent_requests: int = 5,
        sleep_time: int = 1,
        *,
        cookies: httpx.Cookies | CookieJar | None = None,
        ):
        """Reuse a caller-owned cookie jar; omit credentials for cookie-only access.

        Cookies are updated in place, including rotations and deletions. Reuse the
        jar across sequential providers or save it explicitly between processes.
        """
        if (username is None) != (password is None):
            raise ValueError("Provide both username and password, or neither")
        self.cookies = cookies if isinstance(cookies, httpx.Cookies) else httpx.Cookies(cookies)
        
        self.username = username
        self.password = password

        self.chunk_size_days = chunk_size_days
        self.timeout = timeout

        if max_concurrent_requests < 1:
            raise ValueError(f"max concurrent requests should be greater than 0. Got {max_concurrent_requests}")

        self.max_concurrent_requests = max_concurrent_requests
        self.sleep_time = sleep_time

        resource = files("meteo_client").joinpath("data", "sbr.geojson")
        info_data = json.loads(resource.read_text(encoding="utf-8"))
        if not isinstance(info_data, dict) or not info_data.get("features"):
            raise ValueError("Bundled SBR station metadata contains no features")
        self.station_info = {}
        for feature in info_data["features"]:
            props = feature["properties"]
            station_id = str(props["st_id"])
            self.station_info[station_id] = StationInfo(
                id=station_id, provider=self.name(),
                x=props["lon"], y=props["lat"], name=props.get("st_name"),
                sensors=set(SBR_RENAME.values()) - {"datetime"},
            )
        self._client = None
        logger.info("Loaded %s SBR stations", len(self.station_info))

    @classmethod
    def name(cls):
        return "Beratungsring"

    def freq(self, sensor: str) -> str:
        """Return the nominal measurement interval for a standardized sensor name."""
        if sensor not in set(SBR_RENAME.values()) - {"datetime"}:
            raise ValueError(f"Unknown sensor {sensor}")
        return _REQUEST_FREQ

    @property
    def inclusive(self):
        return 'both'

    async def __aenter__(self):
        """Start httpx client that is reused across requests"""
        logger.debug("Opening Beratungsring session")
        if self._client is not None:
            raise ValueError("Beratungsring session is already open")
        self._client = httpx.AsyncClient(timeout=self.timeout, follow_redirects=True)
        self._client.cookies = self.cookies.jar
        try:
            await self._authenticate()
        except BaseException:
            await self._client.aclose()
            self._client = None
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Close connections while retaining authentication cookies."""
        logger.debug("Closing Beratungsring session")
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _authenticate(self):
        """Start the weather SSO flow and submit its CSRF-protected login form."""
        if self._client is None:
            raise ValueError("Initialize client before authenticating")
        page = await self._client.get(
            self.timeseries_url, headers={"User-Agent": self.user_agent},
            follow_redirects=True, timeout=self.timeout,
        )
        page.raise_for_status()
        if self._is_weather_page(page):
            logger.debug("Reusing SBR authenticated session")
            return
        self._raise_login_error(page)
        if page.url.host != "login.beratungsring.org" or page.url.path != "/login":
            raise ValueError("SBR did not return the expected SSO login page")
        if self.username is None:
            raise ValueError(
                "SBR cookies are missing, expired or rejected; supply valid cookies "
                "or both username and password to log in."
            )
        form = _SSOLoginForm()
        form.feed(page.text)
        if not form.found or not form.fields.get("csrf_token"):
            raise ValueError("SBR login form or CSRF token is missing")
        payload = form.fields | {
            "username": self.username, "password": self.password, "remember": "1",
        }
        result = await self._client.post(
            self.login_url, data=payload,
            headers={
                "User-Agent": self.user_agent,
                "Referer": str(page.url),
                "Origin": "https://login.beratungsring.org",
            },
            follow_redirects=True, timeout=self.timeout,
        )
        result.raise_for_status()
        self._raise_login_error(result)
        if not self._is_weather_page(result):
            raise ValueError("SBR login failed: did not return to the weather page")
        logger.debug("SBR SSO login successful")

    @staticmethod
    def _is_weather_page(response: httpx.Response) -> bool:
        return (
            response.url.scheme == "https"
            and response.url.host == "www3.beratungsring.org"
            and response.url.path.rstrip("/") == "/wetterstationen-custom"
        )

    @staticmethod
    def _raise_login_error(response: httpx.Response):
        if (
            response.url.host == "login.beratungsring.org"
            and response.url.params.get("error_type") == "device_limit_reached"
        ):
            raise ValueError(
                "SBR login failed: device_limit_reached. Reuse an existing "
                "authenticated cookie jar or manage registered devices with Beratungsring."
            )

    def _get_available_columns(self, tbl, type):
        if type == 'datetime':
            return [i for i in self._DATUM_COLNAMES if i in tbl.columns]
        elif type == 'create_time':
            return [i for i in self._CREATED_COLNAMES if i in tbl.columns]
        elif type == 'station_id':
            return [i for i in self._STATION_ID_COLNAMES if i in tbl.columns]
        else:
            raise ValueError(f'Invalid type {type} to get available columns.')

    async def get_station_info(self, station_id: str | None = None) -> dict[str, StationInfo] | StationInfo:
        """
        Get station information from local file, as no API is available
        """

        if station_id is None:
            return self.station_info

        station_id = str(station_id)
        return self.station_info[station_id]

    async def get_station_codes(self):
        return list(self.station_info.keys())

    async def get_sensors(self, station_id: str | None = None):
        if station_id is not None:
            return set((await self.get_station_info(station_id)).sensors)
        return set(SBR_RENAME.values()) - {"datetime"}

    async def _create_request_task(
        self, station_id: str, date_range: tuple[datetime.datetime, datetime.datetime], data_type
        ):
        ##watch out for station_id format, should be int??

        if self._client is None:
            raise ValueError("Initialize client before requesting data")

        query_start, query_end = date_range

        def issue_result(severity, code, message, status_code=None):
            return ChunkResult(
                data=None, 
                issues=[
                    RequestIssue(
                        severity=severity,
                        code=code,
                        message=message,
                        station_id=station_id,
                        sensor=None,
                        start=query_start,
                        end=query_end,
                        status_code=status_code,
            )])

        try:
            data_headers = {
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
                "Accept-Language": "en-US,en;q=0.9"
            }
            data_params = {
                "web_page": f"user-stations/{station_id}",
                "graphType": data_type,
                "skippath": "1",
                "id": "/wetterstationen-custom",
                "LANG": "",
                "datefrom": f"{query_start:%Y.%m.%d %H:%M}",
                "dateto": f"{query_end:%Y.%m.%d %H:%M}",
            }

            response = await self._client.get(
                self.timeseries_url,
                params=data_params,
                follow_redirects=True,
                headers=data_headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            if response.url.host == "login.beratungsring.org":
                return issue_result(
                    "error", "authentication_error",
                    "SBR redirected the weather request to login; authenticate again.",
                )
            
            try:
                rows = self._extract_data_from_text(response.text)
                if not rows:
                    return issue_result("warning", "no_data", "No observations available")
                raw_data = self._get_formatted_tbl(rows)
                if not raw_data["station_id"].eq(station_id).all():
                    raise ValueError("Response contains an unexpected station ID")
                # Validate each chunk before accepting it, preserving other chunks on failure.
                normalized = self._transform(raw_data, _RETURN_TIMEZONE)
                if normalized.empty:
                    return issue_result("warning", "no_data", "No supported measurements available")
            except (ValueError, TypeError, OverflowError, SchemaError, SchemaErrors, ParserError) as exc:
                return issue_result("error", "invalid_payload", str(exc))
            return ChunkResult(data=raw_data, issues=[])
        except httpx.TimeoutException as exc:
            return issue_result("error", "timeout", str(exc))
        except httpx.HTTPStatusError as exc:
            return issue_result("error", "http_error", str(exc), exc.response.status_code)
        except httpx.RequestError as exc:
            return issue_result("error", "request_error", str(exc))
        finally:
            await asyncio.sleep(self.sleep_time)

    async def _get_data(self, request: MeteoRequest) -> MeteoResponse:
        available_station_ids = await self.get_station_codes()
        invalid_station_ids = [i for i in request.station_ids if i not in available_station_ids]
        if len(invalid_station_ids) > 0:
            raise ValueError(f"Invalid station_ids {invalid_station_ids}. Choose from {available_station_ids}")

        if request.sensors is not None:
            available_sensors = await self.get_sensors()
            invalid_sensors = [i for i in request.sensors if i not in available_sensors]
            if invalid_sensors:
                raise ValueError(f"Invalid sensors {invalid_sensors}. Choose from {available_sensors}")

        start = request.start.astimezone(_RETURN_TIMEZONE)
        end = request.end.astimezone(_RETURN_TIMEZONE)
        
        dates_split = split_dates(
            start,
            end, 
            freq = _REQUEST_FREQ, 
            n_days = self.chunk_size_days,
            split_on_year = False
            )

        semaphore = asyncio.Semaphore(self.max_concurrent_requests)
        async def fetch(station_id: str, date_range: tuple[datetime.datetime, datetime.datetime], data_type: str):
            async with semaphore:
                return await self._create_request_task(station_id, date_range, data_type)

        ##Build the jobs and async tasks
        jobs = []
        for station_id, date_range in product(request.station_ids, dates_split):
            jobs.append((station_id, date_range, 'meteo'))
        tasks = [asyncio.create_task(fetch(*job)) for job in jobs]

        ##Get the data from the tasks
        raw_responses = []
        try:
            for task in asyncio.as_completed(tasks):
                raw_responses.append(await task)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        
        frames = [result.data for result in raw_responses if result.data is not None]
        if frames:
            prepared_data = self._transform(
                raw_data=pd.concat(frames, ignore_index=True),
                target_timezone=request.tz,
            )
            if request.sensors is not None:
                prepared_data = prepared_data.loc[
                    prepared_data["sensor"].isin(request.sensors)
                ].reset_index(drop=True)
        else:
            prepared_data = empty_output_data(request.tz)

        n_total = len(raw_responses)
        n_failed = sum(
            any(issue.severity == "error" for issue in result.issues)
            for result in raw_responses
        )
        n_succeeded = n_total - n_failed
        issues = [
            issue
            for result in raw_responses
            for issue in result.issues
        ]
        return MeteoResponse(
            provider = self.name(),
            request = request,
            data = prepared_data,
            issues = issues,
            requests_total = n_total,
            requests_succeeded = n_succeeded,
            requests_failed = n_failed,
        )

    def _transform(self, raw_data: pd.DataFrame, target_timezone: tzinfo) -> pd.DataFrame:
        """Return numeric measurements only; event timestamps are not sensors."""
        renamed = raw_data.rename(columns=SBR_RENAME)
        measurement_columns = [
            name for name in SBR_RENAME.values()
            if name != "datetime" and name in renamed.columns
        ]
        result = renamed.melt(
            id_vars=["station_id", "datetime"], value_vars=measurement_columns,
            value_name="value", var_name="sensor",
        )
        result["datetime"] = result["datetime"].dt.tz_convert(target_timezone).dt.as_unit("ns")
        result = result[["datetime", "station_id", "sensor", "value"]]
        return output_data_schema.validate(
            result.sort_values(["datetime", "station_id", "sensor"]).reset_index(drop=True)
        )

    def _extract_data_from_text(self, text: str) -> list[dict]:
        """Decode the JSON array passed to prepareDataset without executing JavaScript."""
        match = re.search(r"\b(?:let|const|var)\s+dataSetOnLoad\s*=\s*prepareDataset\s*\(", text)
        if match is None:
            raise ValueError("Could not find dataSetOnLoad in the response")
        payload, _ = json.JSONDecoder().raw_decode(text[match.end():].lstrip())
        if not isinstance(payload, list):
            raise ValueError("Expected an array of datasets")
        if not payload:
            return []
        if len(payload) != 1 or not isinstance(payload[0], list):
            raise ValueError("Expected one observation dataset")
        rows = payload[0]
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError("Expected observation objects")
        return rows

    def _get_formatted_tbl(self, rows: list[dict]) -> pd.DataFrame:
        """Validate source fields before mapping supported numeric measurements."""
        tbl = pd.DataFrame(rows)
        if tbl.empty:
            return tbl
        station_col = next((c for c in self._STATION_ID_COLNAMES if c in tbl), None)
        date_col = next((c for c in ["x", *self._DATUM_COLNAMES] if c in tbl), None)
        if station_col is None or date_col is None:
            raise ValueError("Missing station ID or measurement timestamp")
        if tbl[station_col].isna().any():
            raise ValueError("Missing station ID")
        result = pd.DataFrame({"station_id": tbl[station_col].astype("str")})
        timestamps = pd.to_numeric(tbl[date_col], errors="raise")
        if timestamps.isna().any() or tbl[date_col].map(lambda v: isinstance(v, bool)).any():
            raise ValueError("Invalid measurement timestamp")
        result["Datum"] = pd.to_datetime(
            timestamps, unit="s", utc=True, errors="raise"
        ).dt.as_unit("ns")
        for column in tbl:
            label = sbr_colmap.get(column, {}).get("kuerzel_de", column)
            if label not in SBR_RENAME or label == "Datum":
                continue
            if label in result:
                raise ValueError(f"Multiple source fields map to {label}")
            values = tbl[column].replace({"null": None, "NULL": None})
            if values.map(lambda v: isinstance(v, bool)).any():
                raise ValueError(f"Boolean value in numeric measurement {column}")
            result[label] = pd.to_numeric(values, errors="raise").astype("float64")
        return result



