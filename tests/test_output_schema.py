from datetime import timezone

import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors, ParserError

from meteo_client.models import MeteoRequest, MeteoResponse, empty_output_data, output_data_schema


@pytest.mark.parametrize("tz", ["UTC", "Europe/Rome"])
def test_empty_and_populated_timezone(tz):
    frame = empty_output_data(tz)
    output_data_schema.validate(frame)
    frame.loc[0] = [pd.Timestamp("2026-01-01", tz=tz), "3", "tair_2m", 2.5]
    frame["datetime"] = frame["datetime"].dt.as_unit("ns")
    output_data_schema.validate(frame)


@pytest.mark.parametrize("empty", [True, False])
def test_naive_datetime_rejected(empty):
    frame = empty_output_data(timezone.utc)
    if not empty:
        frame.loc[0] = [pd.Timestamp("2026-01-01", tz="UTC"), "3", "tair_2m", 2.5]
    frame["datetime"] = frame.datetime.dt.tz_localize(None)
    with pytest.raises((SchemaError, SchemaErrors, ParserError, ValueError)):
        output_data_schema.validate(frame)


def test_response_retains_coerced_values():
    frame = pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=1, tz="UTC").as_unit("ns"),
        "station_id": [3], "sensor": ["tair_2m"], "value": ["2.5"],
    })
    request = MeteoRequest(station_ids=["3"], start="2026-01-01T00:00Z", end="2026-01-02T00:00Z")
    response = MeteoResponse("Beratungsring", request, frame, [], 1, 1, 0)
    assert response.data.station_id.item() == "3"
    assert response.data.value.item() == 2.5


def test_extra_columns_rejected():
    frame = empty_output_data(timezone.utc).assign(extra=1)
    with pytest.raises((SchemaError, SchemaErrors)):
        output_data_schema.validate(frame)

