# Tests

Run from the repository root:

```powershell
uv sync --dev
uv run python -m pytest -q
```

Tests use HTTPX MockTransport and make no live API requests. Async tests use
asyncio.run, so pytest-asyncio is not required.

Coverage includes request validation and DST ordering, metadata caching and
unknown stations, structured request errors and invalid observations, public
async fetching, response counts, skipped-sensor warnings, concurrency limits,
task cleanup, and timestamp transformation. Duplicate observations, including
conflicting values, are preserved for consuming projects to handle.

Provider timestamps must have valid CET/CEST designations. Impossible local
times are reported as invalid_payload errors instead of silently shifted.
Numeric values (including numeric strings) and null values are supported.
Malformed observations reject their request chunk; successful chunks remain
available in the response. The freq(sensor) method accepts standardized names and returns the nominal
measurement interval: 5min for Beratungsring; 5min for OpenMeteoData precipitation
and 10min for its other supported sensors. Unknown names raise ValueError. Unknown station metadata lookups raise KeyError.

Run `uv run pytest` for the current verification results.
