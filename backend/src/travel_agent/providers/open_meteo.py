"""Open-Meteo hourly precipitation connector (ledger O7, decision U3)."""

from datetime import UTC, datetime, timedelta
from typing import Final, Literal

import httpx
from pydantic import HttpUrl, NaiveDatetime

from travel_agent.agent import Clock, ProviderError, WeatherPeriod
from travel_agent.contracts import Location
from travel_agent.providers.retry import Payload, RetryPolicy, fetch_json, payload_error

_URL: Final = "https://api.open-meteo.com/v1/forecast"
_SOURCE_URL: Final = HttpUrl("https://open-meteo.com/")
_PROVIDER: Final = "open_meteo"
_RAIN_ABOVE_PERCENT: Final = 70
_HOUR: Final = timedelta(hours=1)


class _Units(Payload):
    precipitation_probability: Literal["%"]


class _Hourly(Payload):
    time: tuple[NaiveDatetime, ...]
    precipitation_probability: tuple[float | None, ...]


class _Response(Payload):
    hourly_units: _Units
    hourly: _Hourly


class OpenMeteoWeather:
    """``WeatherProvider`` giving one rain flag per forecast hour."""

    def __init__(self, *, client: httpx.Client, retry: RetryPolicy, clock: Clock) -> None:
        self._client = client
        self._retry = retry
        self._clock = clock

    def forecast(
        self, point: Location, window_start: datetime, window_end: datetime
    ) -> tuple[WeatherPeriod, ...]:
        """Return each UTC hour overlapping the window; rain means probability above 70%."""
        request = self._client.build_request(
            "GET",
            _URL,
            params={
                "latitude": point.latitude,
                "longitude": point.longitude,
                "hourly": "precipitation_probability",
                "timezone": "UTC",
                "past_days": 1,  # a gap that began before UTC midnight still gets its hours
            },
            timeout=self._retry.timeout_seconds,
        )
        response = fetch_json(self._client, request, self._retry, _PROVIDER, _Response)
        try:
            return _periods(response.hourly, window_start, window_end, self._clock.now())
        except ValueError as error:
            raise payload_error(_PROVIDER, error) from None


def _periods(
    hourly: _Hourly, window_start: datetime, window_end: datetime, retrieved_at: datetime
) -> tuple[WeatherPeriod, ...]:
    probabilities = {
        time.replace(tzinfo=UTC): probability
        for time, probability in zip(hourly.time, hourly.precipitation_probability, strict=True)
    }
    periods: list[WeatherPeriod] = []
    hour = window_start.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    while hour < window_end:
        probability = probabilities.get(hour)
        if probability is None:
            raise ProviderError(f"{_PROVIDER} forecast has no probability for {hour.isoformat()}")
        periods.append(
            WeatherPeriod(
                applies_from=hour,
                applies_until=hour + _HOUR,
                rain=probability > _RAIN_ABOVE_PERCENT,
                source_url=_SOURCE_URL,
                retrieved_at=retrieved_at,
            )
        )
        hour += _HOUR
    return tuple(periods)
