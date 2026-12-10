import asyncio
import datetime
import json
import logging
import re
from datetime import tzinfo
from itertools import product
from pathlib import Path
from typing import ClassVar
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from ..models import (
    MeteoRequest,
    MeteoResponse,
    RequestIssue,
    StationInfo,
    output_data_schema,
)
from ..utils import split_dates
from .base import MeteoProvider
from .config import sbr_colmap
from .types import ChunkResult

logger = logging.getLogger(__name__)

_RETURN_TIMEZONE = ZoneInfo('Europe/Rome')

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
        "rainStart": "rain_start"
}

class SBRMeteo(MeteoProvider):
    """
    A class to interact with the SBR (Beratungsring) website for retrieving weather station data.
    Handles login, session management, and data extraction.
    """

    base_url = "https://www3.beratungsring.org"
    login_url = base_url + "/mein-sbr/login"
    timeseries_url = base_url + "/wetterstationen-custom"
    stations_url = 'data/sbr.geojson'
    user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"

    ##Possible values for certain columns. May change over time, add new values here
    _DATUM_COLNAMES: ClassVar = ['Datum', 'measurementTime']
    _CREATED_COLNAMES: ClassVar = ['create_time', 'createdAt']
    _STATION_ID_COLNAMES: ClassVar = ['station_id', 'stationId']
    _DROP_COLUMNS: ClassVar = ['mg20', 'mg28', 'create_time', 'Ausf.'] #these columns will be dropped from dataframe. Use original names before applying SBR_rename

    def __init__(
        self, 
        username: str, 
        password: str,
        chunk_size_days: int = 7, 
        timeout: int = 60, 
        max_concurrent_requests: int = 5,
        sleep_time: int = 1,
        ):
        
        self.username = username
        self.password = password

        self.chunk_size_days = chunk_size_days
        self.timeout = timeout

        if max_concurrent_requests < 1:
            raise ValueError(f"max concurrent requests should be greater than 0. Got {max_concurrent_requests}")

        self.max_concurrent_requests = max_concurrent_requests
        self.sleep_time = sleep_time

        station_info_file = Path(self.stations_url)
        if not station_info_file.is_absolute():
            station_info_file = Path(__file__).resolve().parents[2] / station_info_file
        
        if not station_info_file.exists():
            raise ValueError(f"Station info file for SBRMeteo not found. Got {station_info_file}")
        else:
            with station_info_file.open("r", encoding="utf-8") as file:
                info_data = json.load(file)

            if info_data is None or not 'features' in info_data or len(info_data['features']) == 0:
                raise ValueError(f"Invalid station info data: {info_data}")
            
            self.station_info = {str(i['properties']['st_id']): StationInfo(
                                    id = str(i['properties']['st_id']),
                                    provider = self.name(),
                                    y = i['properties'].get('lat'),
                                    x = i['properties'].get('lon'),
                                    elevation = None,
                                    name = i['properties'].get('st_name'),
                                    sensors = list(SBR_RENAME.keys())
                                ) for i in info_data['features']}

            self._client = None
            logger.info(f"Loaded station info file with {len(self.station_info)} stations.")
        
    @classmethod
    def name(cls):
        return "Beratungsring"

    @property
    def freq(self) -> str | None:
        return "5min"

    @property
    def inclusive(self):
        return 'both'

    async def __aenter__(self):
        """Start httpx client that is reused across requests"""
        logger.debug("Opening Beratungsring session")
        self._client = httpx.AsyncClient(timeout = self.timeout)
        try:
            await self._authenticate()
        except Exception as e:
            await self._client.aclose()
            raise
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Start httpx client that is reused across requests"""
        logger.debug("Closing Beratungsring session")
        if self._client is not None:
            await self._client.aclose()

    async def _authenticate(self):
        """
        Log in to SBR website
        """

        if self._client is None:
            raise ValueError("Initialize client before requesting trying to authenticate")

        login_payload = {
            "ajaxform": "84",
            "login": "84",
            "path": "",
            "username": self.username,
            "password": self.password,
            "remember": "1"
        }

        # Headers (some websites require headers to mimic a browser request)
        login_headers = {
            "User-Agent": self.user_agent,
            "Referer": self.login_url,
            "Origin": "https://www3.beratungsring.org"
        }

        # Send the POST request with form data
        login_response = await self._client.post(
            self.login_url,
            data=login_payload,
            headers=login_headers,
            follow_redirects=True,
            timeout=self.timeout,
        )
        login_response.raise_for_status()

        # Check if login was successful
        if "Logindaten vergessen" in login_response.text:
            raise ValueError("Login failed! Check your credentials.")
        else:
            logger.debug('Login successful!')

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
        return [i for i in SBR_RENAME if i != 'Datum']

    async def _create_request_task(
        self, station_id: str, date_range: tuple[datetime, datetime], data_type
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
                        sensor=sensor,
                        start=query_start,
                        end=query_end,
                        status_code=status_code,
            )])

        try:
            data_headers = {
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
                "Accept-Encoding": "gzip, deflate, br, zstd",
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
                headers=data_headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            
            payload = response.text
            try:
                rows = self._extract_data_from_text(payload)
            except Exception as e:
                message = "Error extracting data from response text"
                logger.error(message)
                return issue_result("error", "parsing_error", message)

            if len(rows) == 0:
                message = "No data extracted from response text"
                logger.error(message)
                return issue_result("error", "parsing_error", message)

            try:
                raw_data = self._get_formatted_tbl(rows)
            except Exception as e:
                message = "Error formatting extracted data"
                logger.error(message)
                return issue_result("error", "parsing_error", message)

            if len(raw_data) == 0:
                message = "No data available"
                logger.warning(message)
                return issue_result("warning", "no_data", message)
            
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
            freq = self.freq, 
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
                prepared_data = prepared_data.loc[prepared_data['sensor'].isin(request.sensors)]
        else:
            prepared_data = output_data_schema.example(size=0)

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

    def _transform(self, raw_data: pd.DataFrame | None, target_timezone: tzinfo) -> pd.DataFrame | None:
        """
        Transform the raw HTML responses into a standardized DataFrame format.
        
        Args:
            raw_data: List of raw HTML response texts
            
        Returns:
            pd.DataFrame: Transformed data in standardized format
        """
        if raw_data is None:
            return None
            
        ## Drop unnecessary columns
        for col_drop in self._DROP_COLUMNS:
            if col_drop in raw_data.columns:
                raw_data.drop(columns = col_drop, inplace = True)
            
        raw_data = raw_data.rename(columns = SBR_RENAME)

        raw_data = raw_data.melt(id_vars = ['station_id', 'datetime'], value_name = 'value', var_name = 'sensor')

        # if raw_data[['datetime', 'station_id', 'model']].duplicated().any():
        #     logger.warning("Found duplicates for ['datetime', 'station_id', 'model']. They will be dropped")
        #     raw_data.drop_duplicates(subset = ['datetime', 'station_id', 'model'], inplace = True)

        raw_data['datetime'] = raw_data['datetime'].dt.tz_convert(target_timezone)
        return raw_data.sort_values(["datetime", "station_id"]).reset_index(drop=True)

    def _extract_data_from_text(
        self,
        text: str,
        pattern: str = r"let\s+dataSetOnLoad\s*=\s*prepareDataset\(\[\[(\{.*?\})\]\]",
        n_group: int = 1,
    ) -> list[dict[str, str]]:
        """
        Extracts data from the HTML response text based on a given pattern.

        Args:
            text (str): The HTML response text.
            pattern (str): The regex pattern to search for.
            n_group (int): The group number to extract from the regex match.
            
        Returns:
            List[Dict[str, str]]: A list of dictionaries, where each dictionary represents a row of data.
        """
        p_match = re.search(pattern, text, re.DOTALL)
        if not p_match:
            raise ValueError(f"Could not find pattern {pattern} in the text.")

        text = p_match.group(n_group)
        data = [i.strip('}').strip('{').split(',') for i in text.split('},{')]

        rows = []
        for n in data:
            row = {j.split(':')[0]: j.split(':')[1] for j in n if ':' in j}
            if row:  # Only add non-empty rows
                rows.append(row)
                
        return rows

    def _assign_dtype(self, tbl: pd.DataFrame) -> pd.DataFrame:
        """
        Assigns appropriate data types to DataFrame columns based on sbr_colmap.
        
        Args:
            tbl: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with corrected data types
        """
        tbl_re = tbl.copy()
        for col in tbl_re.columns:
            try:
                unit = sbr_colmap.get(col, {'einheit': ''})['einheit']

                # normalize null-ish sentinels
                tbl_re[col] = tbl_re[col].replace({"null": np.nan, "NULL": np.nan, None: np.nan})

                if unit in ["mm", "degC", "%", "m*s-1"]:
                    tbl_re[col] = pd.to_numeric(tbl_re[col], errors="coerce").astype("float64")
                elif unit == "Ein/Aus":
                    tbl_re[col] = pd.to_numeric(tbl_re[col], errors="coerce").astype("Int64")
                else:
                    tbl_re[col] = tbl_re[col].astype(str)
            except Exception as e:
                logger.warning(f"Error assigning dtype of column {col}: {e}")
                
        return tbl_re

    def _get_formatted_tbl(self, rows: list[dict[str, str]]) -> pd.DataFrame:
        """
        Formats the extracted data into a pandas DataFrame.

        Args:
            rows: A list of dictionaries, where each dictionary represents a row of data.

        Returns:
            pd.DataFrame: A pandas DataFrame containing the formatted data.
        """
        if not rows:
            return pd.DataFrame()
            
        tbl = pd.DataFrame.from_dict(rows)
        tbl.rename(columns=lambda x: x.strip('"'), inplace=True)
        tbl = self._assign_dtype(tbl)
        tbl.rename(columns=lambda x: sbr_colmap[x]['kuerzel_de'] if x in sbr_colmap.keys() else x, inplace=True)
        tbl.rename(columns={'x': 'Datum'}, inplace=True)

        # Handle column conversions with error handling
        station_id_columns = self._get_available_columns(tbl, 'station_id')
        if station_id_columns:
            station_id_name = station_id_columns[0]
            try:
                tbl[station_id_name] = tbl[station_id_name].apply(lambda x: x.strip('"') if pd.notna(x) else x)
                tbl.rename(columns = {station_id_name: 'station_id'}, inplace = True)
            except Exception as e:
                logger.warning(f"Error processing station_id: {e}")
        else:
            station_id_names = " or ".join(self._STATION_ID_COLNAMES)
            raise ValueError(
                f"No columns named {station_id_names} found in SBR data. "
                "Please check schema returned by api and update SBRMeteo accordingly."
            )

        datetime_columns = self._get_available_columns(tbl, 'datetime')
        if datetime_columns:
            datetime_name = datetime_columns[0]
            try:
                numeric_ts = pd.to_numeric(tbl[datetime_name], errors="coerce")
                tbl[datetime_name] = (
                    pd.to_datetime(numeric_ts, unit="s", errors="coerce")
                    .dt.tz_localize("UTC") ##timestamp in html is in UTC!
                    .dt.floor(self.freq)
                )
                tbl.rename(columns={datetime_name: "Datum"}, inplace=True)
            except Exception as e:
                logger.warning(f"Error converting Datum: {e}")
        else:
            datum_names = " or ".join(self._DATUM_COLNAMES)
            raise ValueError(
                f"No columns named {datum_names} found in SBR data. "
                "Please check schema returned by api and update SBRMeteo accordingly."
            )
 
        create_time_column = self._get_available_columns(tbl, 'create_time')
        if create_time_column:
            create_time_name = create_time_column[0]
            try:
                numeric_ct = pd.to_numeric(tbl[create_time_name], errors="coerce")
                tbl[create_time_name] = (
                    pd.to_datetime(numeric_ct, unit="s", errors="coerce")
                    .dt.tz_localize("UTC")
                )
                tbl.rename(columns={create_time_name: "create_time"}, inplace=True)
            except Exception as e:
                logger.warning(f"Error converting create_time: {e}")
        else:
            created_names = " or ".join(self._CREATED_COLNAMES)
            logger.warning(f"No columns named {created_names} found in SBR data.")

        try:
            if 'rainStart' in tbl.columns:
                tbl['rainStart'] = tbl['rainStart'].apply(lambda x: x.strip('"') if pd.notna(x) else x)
                tbl['rainStart'] = pd.to_datetime(tbl['rainStart'], format='%Y-%m-%d %H', errors='coerce')
                tbl['rainStart'] = tbl['rainStart'].dt.tz_localize(tz = _RETURN_TIMEZONE).dt.tz_convert('UTC')
        except Exception as e:
            logger.warning(f"Error converting rainStart: {e}")

        return tbl



