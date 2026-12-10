from dataclasses import dataclass
from datetime import datetime, tzinfo
from typing import Annotated, Literal, Self

import pandas as pd
import pandera.pandas as pa
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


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

def to_utc_timestamp(input: datetime | pd.Timestamp | str, raise_missing_timezone: bool = False):
    
    ts = pd.Timestamp(input)
    if ts.tz is None:
        if raise_missing_timezone:
            raise ValueError("Missing timezone in input date")
        ts = ts.tz_localize('UTC')
    else:
        ts = ts.tz_convert('UTC')

    return ts


Identifier = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class StationInfo(BaseModel):
    id: str
    provider: Literal['OpenMeteoData', 'Beratungsring']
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
        if to_utc_timestamp(self.start) >= to_utc_timestamp(self.end):
            raise ValueError("start date must be before end date")

        return self

    @property
    def tz(self) -> tzinfo:
        return self.start.tzinfo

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

def is_timezone_aware(s) -> bool:
    if s.empty:
        return True
    if not pd.api.types.is_datetime64_any_dtype(s):
        return False
    return getattr(s.dt, "tz", None) is not None

output_data_schema = pa.DataFrameSchema(
    columns={
        "datetime": pa.Column(pd.DatetimeTZDtype, nullable=False),
        "station_id": pa.Column(str, coerce=True, nullable=False),
        "sensor": pa.Column(str, nullable=False, required=True),
        "value": pa.Column(float, nullable = True, required = True, coerce = True)
    },
    index = pa.Index(int),
    # unique = ['datetime', 'station_id'],
    strict = False
)

@dataclass
class MeteoResponse:
    provider: Literal['OpenMeteoData', 'Beratungsring']
    request: MeteoRequest
    data: pd.DataFrame
    issues: list[RequestIssue]
    requests_total: int
    requests_succeeded: int
    requests_failed: int

    def __post_init__(self):
        self.data = output_data_schema.validate(self.data)