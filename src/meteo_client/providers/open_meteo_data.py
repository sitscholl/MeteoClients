import asyncio
import datetime
import logging
from itertools import product
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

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
from .types import ChunkResult

logger = logging.getLogger(__name__)

_RETURN_TIMEZONE = ZoneInfo('Europe/Rome')
_REQUEST_FREQ = "5min"
_OPEN_METEO_RENAME = {
    "LT": "tair_2m",
    "LF": "relative_humidity",
    "N": "precipitation",
    "WG": "wind_speed",
    "WR": "wind_direction",
    "WG.BOE": "wind_gust",
    "LD.RED": "air_pressure",
    "SD": "sun_duration",
    "GS": "solar_radiation",
    "HS": "snow_height",
    "W": "water_level",
    "Q": "discharge",
}

# Translate public sensor names only at the API boundary.
_OPEN_METEO_SENSOR_CODES = {
    name: code for code, name in _OPEN_METEO_RENAME.items()
}

###Sensor description for OpenMeteoProvider
# LT = Lufttemperatur in °C
# LF = Luftfeuchte in %
# N = Niederschlag in mm
# WG = mittlere Windgeschwindigkeit in m/s
# WR = mittlere Windrichtung in Grad
# WG.BOE = Windböe in m/s
# LD.RED = reduzierter Luftdruck in hPa
# SD = Sonnenscheindauer in Sekunden
# GS = Globalstrahlung in W/m²
# HS = Schneehöhe in cm
# W = Wasserstand in cm
# Q = Durchfluss in m³/s

class OpenMeteoProvider(MeteoProvider):
    """Use standardized sensor names in metadata, requests, data, and issues."""

    base_url = "https://geoservices.buergernetz.bz.it/services/meteo/v1"
    sensors_url = base_url + "/sensors"
    stations_url = base_url + "/stations"
    timeseries_url = base_url + "/timeseries"

    def __init__(
            self, 
            chunk_size_days: int = 365, 
            timeout: int = 20, 
            max_concurrent_requests: int = 5,
            sleep_time: int = 1,
        ):

        self.chunk_size_days = chunk_size_days
        self.timeout = timeout

        if max_concurrent_requests < 1:
            raise ValueError(f"max concurrent requests should be greater than 0. Got {max_concurrent_requests}")

        self.max_concurrent_requests = max_concurrent_requests
        self.sleep_time = sleep_time

        self.station_info = None
        self._station_catalog = None
        self._station_info_lock = asyncio.Lock()

        self._client = None

    async def __aenter__(self):
        logger.debug("Opening OpenMeteoProvider session")
        self._client = httpx.AsyncClient()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        logger.debug("Closing OpenMeteoProvider session")
        if self._client is not None:
            await self._client.aclose()

    def __enter__(self):
        raise RuntimeError("Use 'async with OpenMeteoProvider()' for async context management.")

    def __exit__(self, exc_type, exc_value, traceback):
        raise RuntimeError("Use 'async with OpenMeteoProvider()' for async context management.")

    @classmethod
    def name(cls):
        return "OpenMeteoData"

    def freq(self, sensor: str) -> str:
        """Return the nominal measurement interval for a standardized sensor name."""
        if sensor not in _OPEN_METEO_SENSOR_CODES:
            raise ValueError(f"Unknown sensor {sensor}")
        return "5min" if sensor == "precipitation" else "10min"

    @property
    def inclusive(self):
        return "both"
        
    async def _load_station_catalog(self):
        """Load station properties without sensor requests; caller holds the lock."""
        if self._station_catalog is not None:
            return
        if self._client is None:
            raise ValueError("Initialize client before querying station info")
        response = await self._client.get(self.stations_url, timeout=self.timeout)
        response.raise_for_status()
        features = response.json()["features"]
        if not features:
            raise ValueError("Error retrieving station info. Response data contains no features")
        self._station_catalog = {
            str(feature["properties"]["SCODE"]): feature["properties"]
            for feature in features
        }

    async def get_station_info(self, station_id: str | None = None) -> dict[str, StationInfo] | StationInfo:
        """Return complete metadata for one station, or explicitly load all stations."""
        async with self._station_info_lock:
            if station_id is not None and self.station_info is not None and station_id in self.station_info:
                return self.station_info[station_id]
            # Allow an already populated metadata cache to serve offline callers.
            if self.station_info is not None and self._station_catalog is None:
                return self.station_info if station_id is None else self.station_info[station_id]

            await self._load_station_catalog()
            station_ids = list(self._station_catalog) if station_id is None else [station_id]
            if station_id is not None and station_id not in self._station_catalog:
                raise KeyError(station_id)
            if self.station_info is None:
                self.station_info = {}
            for current_id in station_ids:
                if current_id in self.station_info:
                    continue
                station_props = self._station_catalog[current_id]
                sensors_response = await self._client.get(
                    self.sensors_url, params={"station_code": current_id},
                    timeout=self.timeout,
                )
                sensors_response.raise_for_status()
                sensor_codes = {str(item["TYPE"]) for item in sensors_response.json()}
                unknown_codes = sensor_codes - _OPEN_METEO_RENAME.keys()
                if unknown_codes:
                    logger.debug(
                        "Ignoring unsupported sensor codes for station %s: %s",
                        current_id, sorted(unknown_codes),
                    )
                self.station_info[current_id] = StationInfo(
                    id=current_id,
                    provider=self.name(),
                    x=station_props.get("LONG"),
                    y=station_props.get("LAT"),
                    elevation=station_props.get("ALT"),
                    name=station_props.get("NAME_D"),
                    sensors={
                        _OPEN_METEO_RENAME[code]
                        for code in sensor_codes if code in _OPEN_METEO_RENAME
                    },
                )
            return self.station_info if station_id is None else self.station_info[station_id]

    async def get_station_codes(self):
        """List station IDs without fetching their sensor metadata."""
        async with self._station_info_lock:
            if self._station_catalog is None and self.station_info is not None:
                return list(self.station_info)
            await self._load_station_catalog()
            return list(self._station_catalog)

    async def get_sensors(self):
        """List supported sensors across all stations, loading metadata as needed."""
        info = await self.get_station_info()
        return {sensor for station in info.values() for sensor in station.sensors}

    async def _create_request_task(
        self, station_id: str, date_range: tuple[datetime.datetime, datetime.datetime], sensor: str
        ) -> ChunkResult:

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
                        sensor=sensor,
                        start=query_start,
                        end=query_end,
                        status_code=status_code,
            )])

        try:
            data_params = {
                "station_code": station_id,
                "sensor_code": _OPEN_METEO_SENSOR_CODES[sensor],
                "date_from": query_start.strftime("%Y%m%d%H%M"),
                "date_to": query_end.strftime("%Y%m%d%H%M")
            }
            response = await self._client.get(
                    self.timeseries_url, params = data_params,
                    timeout=self.timeout
                )
            response.raise_for_status()

            try:
                payload = response.json()
            except ValueError as exc:
                return issue_result("error", "invalid_payload", str(exc))

            if not isinstance(payload, list) or any(
                not isinstance(row, dict) or not {"DATE", "VALUE"} <= row.keys()
                for row in payload
            ):
                return issue_result(
                    "error", "invalid_payload",
                    "Expected a list of observations with DATE and VALUE fields.",
                )

            response_data = pd.DataFrame(payload)

            if len(response_data) == 0:
                message = f"No data found for {data_params}"
                logger.warning(message)
                return issue_result("warning", "no_data", message)

            try:
                self._parse_dates(response_data["DATE"])
                response_data["VALUE"] = pd.to_numeric(response_data["VALUE"], errors="raise")
                if response_data["VALUE"].isin([float("inf"), float("-inf")]).any():
                    raise ValueError("VALUE must be finite or null.")
                if any(isinstance(row["VALUE"], bool) for row in payload):
                    raise ValueError("VALUE must be numeric or null, not boolean.")
            except (ValueError, TypeError, OverflowError) as exc:
                return issue_result("error", "invalid_payload", str(exc))

            response_data['sensor'] = sensor
            response_data['station_id'] = station_id

            return ChunkResult(data=response_data, issues=[])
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
        
        selected_stations = {
            station_id: await self.get_station_info(station_id)
            for station_id in dict.fromkeys(request.station_ids)
        }
        available_sensors = {
            sensor for station in selected_stations.values() for sensor in station.sensors
        }
        if request.sensors is not None:
            invalid_sensors = [i for i in request.sensors if i not in _OPEN_METEO_SENSOR_CODES]
            if len(invalid_sensors) > 0:
                raise ValueError(f"Invalid sensors {invalid_sensors}. Choose from {sorted(_OPEN_METEO_SENSOR_CODES)}")
            requested_sensors = request.sensors
        else:
            requested_sensors = available_sensors

        start = request.start.astimezone(_RETURN_TIMEZONE)
        end = request.end.astimezone(_RETURN_TIMEZONE)

        # Split on the finest native interval; preserve each sensor\'s resolution.
        dates_split = split_dates(
            start,
            end,
            freq=_REQUEST_FREQ,
            n_days=self.chunk_size_days,
            split_on_year=False,
        )

        semaphore = asyncio.Semaphore(self.max_concurrent_requests)
        async def fetch(station_id: str, date_range: tuple[datetime.datetime, datetime.datetime], sensor: str):
            async with semaphore:
                return await self._create_request_task(station_id, date_range, sensor)

        ##Build the jobs and async tasks
        request_issues = []
        jobs = []
        warned_combinations = []
        for station_id, date_range, sensor in product(request.station_ids, dates_split, requested_sensors):
            if (station_id, sensor) in warned_combinations:
                continue
            
            station_info = selected_stations[station_id]
            if sensor not in station_info.sensors:
                message = f"Sensor {sensor} not available for station {station_id}."
                logger.warning(message)
                warned_combinations.append((station_id, sensor))
                request_issues.append(RequestIssue(
                    severity='warning', code = 'no_data', message = message, station_id = station_id, sensor = sensor, start = start, end = end
                ))
                continue

            jobs.append((station_id, date_range, sensor))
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
        else:
            prepared_data = empty_output_data(request.tz)

        n_total = len(raw_responses)
        n_failed = sum(
            any(issue.severity == "error" for issue in result.issues)
            for result in raw_responses
        )
        n_succeeded = n_total - n_failed
        issues = request_issues + [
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

    @staticmethod
    def _parse_dates(dates: pd.Series) -> pd.Series:
        """Validate provider timestamps and resolve their explicit CET/CEST offsets."""
        valid = dates.astype("string").str.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:CET|CEST)", na=False
        )
        if not valid.all():
            raise ValueError("DATE must contain a timestamp ending in CET or CEST.")
        # Explicit offsets distinguish both occurrences of the autumn repeated hour.
        with_offsets = dates.str.replace("CEST", "+0200", regex=False).str.replace(
            "CET", "+0100", regex=False
        )
        parsed = pd.to_datetime(
            with_offsets, format="%Y-%m-%dT%H:%M:%S%z", utc=True, errors="raise"
        )
        local = parsed.dt.tz_convert(_RETURN_TIMEZONE)
        expected = dates.str.replace("CEST", "", regex=False).str.replace("CET", "", regex=False)
        if not local.dt.strftime("%Y-%m-%dT%H:%M:%S").eq(expected).all():
            raise ValueError("DATE has an invalid local time or CET/CEST designation.")
        return parsed

    def _transform(self, raw_data: pd.DataFrame | None, target_timezone: datetime.tzinfo):
        if raw_data is None:
            return None
        raw_data = raw_data.copy()
        raw_data["datetime"] = self._parse_dates(raw_data["DATE"]).dt.tz_convert(target_timezone).dt.as_unit("ns")
        raw_data = raw_data.rename(columns = {'VALUE': 'value'}).drop(columns=['DATE'])
        return output_data_schema.validate(raw_data[["datetime", "station_id", "sensor", "value"]].sort_values(["datetime", "station_id"]).reset_index(drop=True))

