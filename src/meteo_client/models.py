from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel


class StationInfo(BaseModel):
    id: str
    provider: Literal['OpenMeteoData']
    name: str | None
    x: float
    y: float
    elevation: float | None
    sensors: Iterable[str]


class MeteoRequest(BaseModel):
    station_ids: list[str]
    start: datetime
    end: datetime
    sensors: list[str] | None = None
    tz: ZoneInfo


@dataclass(frozen=True)
class RequestIssue:
    severity: Literal["warning", "error"]
    code: str   # "no_data", "timeout", "http_error", ...
    message: str
    station_id: str
    sensor: str
    start: datetime
    end: datetime
    status_code: int | None = None

@dataclass
class MeteoResponse:
    provider: Literal['OpenMeteoData']
    request: MeteoRequest
    data: pd.DataFrame
    issues: list[RequestIssue]
    requests_total: int
    requests_succeeded: int
    requests_failed: int