from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator, StringConstraints


def parse_datetime(value) -> datetime:
    try:
        parsed = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"Datetime could not be parsed with error: {exc}") from exc

    if pd.isna(parsed):
        raise ValueError(f"Datetime value {value!r} could not be parsed.")

    if parsed.tz is None:
        raise ValueError("Datetime value must be timezone aware.")

    return parsed.to_pydatetime()


Identifier = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class StationInfo(BaseModel):
    id: str
    provider: Literal['OpenMeteoData']
    name: str | None = None
    x: float
    y: float
    elevation: float | None = None
    sensors: set[str]


class MeteoRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
    )

    station_ids: Annotated[list[Identifier], Field(min_length=1)]
    start: Annotated[datetime, BeforeValidator(parse_datetime)]
    end: Annotated[datetime, BeforeValidator(parse_datetime)]
    sensors: Annotated[list[Identifier], Field(min_length=1)] | None = None

    @model_validator(mode='after')
    def validate_dates(self) -> Self:        
        if self.start > self.end:
            raise ValueError("start date must be before end date")

        return self

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.start.tzinfo)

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