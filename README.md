# meteo-client

Async clients for OpenMeteoData and Beratungsring weather observations.

Use providers with `async with`, then call
`get_data(station_ids, start, end, sensors=None)`. Dates must be timezone aware;
output uses the start date's timezone. The station-based request interface is
shared by both providers.

## Output contract

Every response contains a Pandera-validated dataframe with exactly these columns:

- `datetime`: timezone-aware datetime64 with nanosecond precision.
- `station_id`: string identifier.
- `sensor`: provider's public measurement identifier.
- `value`: floating-point measurement; missing values are allowed, infinities are not.

Empty results have the same columns and dtypes. Duplicate observations are
preserved, including conflicting values. The dataframe index is not an
observation identifier.

Both providers use standardized sensor names (for example `tair_2m` and
`precipitation`) in station metadata, requests, returned data, and issue records.
OpenMeteoData translates these names to native API codes internally; callers must
use `tair_2m` instead of `LT`, and `precipitation` instead of `N`. Unknown API
sensor codes are excluded from station metadata with a debug log message.
Data fetches load sensor metadata only for the selected stations and cache it.
Explicit calls to `get_station_info()` without a station ID or `get_sensors()`
load metadata for all stations. Supported sensors absent from a requested station
produce a `no_data` issue; unrecognized sensor names are rejected.
Measurement intervals remain provider-specific. Values retain source units;
the schema does not convert units
or resample observations. SBR temperature is in degrees Celsius, precipitation
in millimetres, wind in metres per second, humidity and leaf wetness in percent,
and irrigation/Mills-period start are numeric flags.

`sensors=None` returns all supported measurements present in the response.
For Beratungsring, a subset is filtered locally after fetching all measurements;
it does not reduce download volume. Event timestamps such as `rainStart`,
diagnostic fields and unknown source fields are excluded from the numeric
measurement table. Station sensor metadata lists supported SBR measurement
types, not verified per-station availability.

Expected upstream failures are returned in `response.issues`, preserving valid
chunks. A chunk-wide SBR issue has `sensor=None`. Request counts describe
timeseries HTTP chunks, excluding login and metadata requests. Empty successful
chunks count as succeeded and carry a warning.

## Bundled station metadata

Beratungsring always loads `meteo_client/data/sbr.geojson` using
`importlib.resources`. There is no external file override. Update the bundled
snapshot in the package when station metadata changes.

Hatchling includes the package directory in the wheel. Run `uv build` to build
the source archive and wheel, and verify that both contain the GeoJSON.

## Development

Run `uv run pytest`. Tests use mocked HTTP responses and do not require
credentials. The SBR parser expects a JSON-compatible array passed to
`prepareDataset`; real authenticated responses should be checked when the
upstream page changes. JavaScript is never executed.

The example `scripts/fetch_beratungsring.py` reads credentials from
`SBR_USERNAME` and `SBR_PASSWORD`.
