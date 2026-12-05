"""Google Maps connector: agent tools search, Places API (New) details (ledger O4-O6)."""

from datetime import date, datetime, timedelta
from math import ceil, floor
from typing import Annotated, Final
from zoneinfo import ZoneInfo

import httpx
from pydantic import AwareDatetime, HttpUrl, StringConstraints

from travel_agent.agent import (
    Clock,
    MapsOpening,
    MapsPlace,
    MapsRoute,
    ProviderError,
    TransitSegment,
)
from travel_agent.contracts import (
    IanaTimezone,
    Location,
    OpeningAccessClaim,
    OpeningStatus,
    OpenInterval,
    TransferWalk,
    TransportMode,
)
from travel_agent.providers.retry import Payload, RetryPolicy, fetch_json, payload_error

_SEARCH_URL: Final = "https://mapstools.googleapis.com/v1:searchText"
_DETAILS_URL: Final = "https://places.googleapis.com/v1/places/"
_DETAILS_FIELDS: Final = "displayName,currentOpeningHours,timeZone"
_AGENT_ROUTES_URL: Final = "https://mapstools.googleapis.com/v1:computeRoutes"
_TRANSIT_ROUTES_URL: Final = "https://routes.googleapis.com/directions/v2:computeRoutes"
_TRANSIT_FIELDS: Final = ",".join(
    [
        "routes.duration",
        "routes.distanceMeters",
        "routes.legs.steps.travelMode",
        "routes.legs.steps.staticDuration",
        "routes.legs.steps.transitDetails",
    ]
)
_AGENT_TRAVEL_MODES: Final = {TransportMode.WALKING: "WALK", TransportMode.TAXI_RIDESHARE: "DRIVE"}
_PROVIDER: Final = "google_maps"
_OPENING_DAYS: Final = 7


class _LatLng(Payload):
    latitude: float
    longitude: float


class _Links(Payload):
    placeUrl: HttpUrl


class _FoundPlace(Payload):
    id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]  # used as a URL path segment
    location: _LatLng
    googleMapsLinks: _Links


class _SearchResponse(Payload):
    places: tuple[_FoundPlace, ...] = ()  # the API omits the list when nothing matches


class _Text(Payload):
    text: str


class _Zone(Payload):
    id: IanaTimezone


class _Date(Payload):
    year: int
    month: int
    day: int


class _HoursPoint(Payload):
    hour: int = 0  # proto3 JSON omits zero-valued fields
    minute: int = 0
    date: _Date | None = None  # absent only on the open point of a 24-hour place


class _Period(Payload):
    open: _HoursPoint
    close: _HoursPoint | None = None  # absent means open 24 hours


class _OpeningHours(Payload):
    periods: tuple[_Period, ...] = ()


class _Details(Payload):
    displayName: _Text
    timeZone: _Zone
    currentOpeningHours: _OpeningHours | None = None


_Duration = Annotated[str, StringConstraints(pattern=r"^[0-9]+(\.[0-9]+)?s$")]


class _Stop(Payload):
    name: str


class _StopDetails(Payload):
    departureStop: _Stop
    arrivalStop: _Stop
    departureTime: AwareDatetime
    arrivalTime: AwareDatetime


class _Agency(Payload):
    uri: HttpUrl | None = None


class _TransitLine(Payload):
    name: str | None = None
    nameShort: str | None = None
    agencies: tuple[_Agency, ...] = ()


class _TransitDetails(Payload):
    stopDetails: _StopDetails
    transitLine: _TransitLine


class _Step(Payload):
    travelMode: str
    staticDuration: _Duration
    transitDetails: _TransitDetails | None = None  # present on TRANSIT steps only


class _Leg(Payload):
    steps: tuple[_Step, ...] = ()


class _Route(Payload):
    distanceMeters: int
    duration: _Duration


class _TransitRoute(_Route):
    legs: tuple[_Leg, ...]


class _RoutesResponse(Payload):
    routes: tuple[_Route, ...] = ()  # the APIs omit the list when no route exists


class _TransitRoutesResponse(Payload):
    routes: tuple[_TransitRoute, ...] = ()


class GoogleMaps:
    """``MapsProvider`` over Google Maps agent tools, Places API (New) and Routes API."""

    def __init__(
        self, *, client: httpx.Client, api_key: str, retry: RetryPolicy, clock: Clock
    ) -> None:
        self._client = client
        self._retry = retry
        self._clock = clock
        self._headers = {"X-Goog-Api-Key": api_key}

    def find_place(self, query: str) -> MapsPlace | None:
        """Return the top place with its label and hours, or ``None`` when nothing matches."""
        search = self._fetch("POST", _SEARCH_URL, {}, {"textQuery": query}, _SearchResponse)
        if not search.places:
            return None
        found = search.places[0]
        details = self._fetch(
            "GET", _DETAILS_URL + found.id, {"X-Goog-FieldMask": _DETAILS_FIELDS}, None, _Details
        )
        try:
            return _place(found, details, self._clock.now())
        except ValueError as error:
            raise payload_error(_PROVIDER, error) from None

    def route(
        self, origin: Location, destination: Location, mode: TransportMode, zone: str
    ) -> MapsRoute | None:
        """Return the top route for ``mode``, or ``None`` when none exists; ignores ``zone``."""
        if mode == TransportMode.PUBLIC_TRANSIT:
            return self._transit_route(origin, destination)
        # Agent tools waypoints take "latLng" directly (QA1, compute_routes MCP reference).
        body: dict[str, object] = {
            "origin": _lat_lng(origin),
            "destination": _lat_lng(destination),
            "travelMode": _AGENT_TRAVEL_MODES[mode],
        }
        response = self._fetch("POST", _AGENT_ROUTES_URL, {}, body, _RoutesResponse)
        if not response.routes:
            return None
        try:
            return _route(response.routes[0])
        except ValueError as error:
            raise payload_error(_PROVIDER, error) from None

    def _transit_route(self, origin: Location, destination: Location) -> MapsRoute | None:
        # Routes API waypoints nest the coordinates under "location".
        body: dict[str, object] = {
            "origin": {"location": _lat_lng(origin)},
            "destination": {"location": _lat_lng(destination)},
            # shortcut: transit departs "now" (no time parameter); pass the leg's departure time
            # if Phase 5 shows later-today legs are wrong
            "travelMode": "TRANSIT",
        }
        headers = {"X-Goog-FieldMask": _TRANSIT_FIELDS}
        response = self._fetch("POST", _TRANSIT_ROUTES_URL, headers, body, _TransitRoutesResponse)
        if not response.routes:
            return None
        try:
            return _transit_route(response.routes[0])
        except ValueError as error:
            raise payload_error(_PROVIDER, error) from None

    def _fetch[T: Payload](
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, object] | None,
        shape: type[T],
    ) -> T:
        request = self._client.build_request(
            method,
            url,
            headers={**self._headers, **headers},
            json=body,
            timeout=self._retry.timeout_seconds,
        )
        return fetch_json(self._client, request, self._retry, _PROVIDER, shape)


def _place(found: _FoundPlace, details: _Details, retrieved_at: datetime) -> MapsPlace:
    return MapsPlace(
        place_id=found.id,
        label=details.displayName.text,
        latitude=found.location.latitude,
        longitude=found.location.longitude,
        maps_url=found.googleMapsLinks.placeUrl,
        retrieved_at=retrieved_at,
        openings=_openings(details, retrieved_at),
    )


def _openings(details: _Details, now: datetime) -> tuple[MapsOpening, ...]:
    """One opening per local day from today, clipped to local midnight (ledger O5)."""
    if details.currentOpeningHours is None:
        return ()
    zone = ZoneInfo(details.timeZone.id)
    periods = details.currentOpeningHours.periods
    today = now.astimezone(zone).date()
    days = [_day_bounds(today + timedelta(days=offset), zone) for offset in range(_OPENING_DAYS)]
    if any(period.close is None for period in periods):
        return tuple(_opening(start, end, [(start, end)]) for start, end in days)
    spans = [(_at(period.open, zone), _at(period.close, zone)) for period in periods]
    return tuple(_opening(start, end, sorted(_clip(spans, start, end))) for start, end in days)


def _day_bounds(day: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    following = day + timedelta(days=1)
    return (
        datetime(day.year, day.month, day.day, tzinfo=zone),
        datetime(following.year, following.month, following.day, tzinfo=zone),
    )


def _at(point: _HoursPoint | None, zone: ZoneInfo) -> datetime:
    if point is None or point.date is None:
        raise ProviderError(f"{_PROVIDER} opening hours have a period point without a date")
    day = point.date
    return datetime(day.year, day.month, day.day, point.hour, point.minute, tzinfo=zone)


def _clip(
    spans: list[tuple[datetime, datetime]], start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    clipped = [(max(opens, start), min(closes, end)) for opens, closes in spans]
    return [(opens, closes) for opens, closes in clipped if opens < closes]


def _opening(start: datetime, end: datetime, spans: list[tuple[datetime, datetime]]) -> MapsOpening:
    claim = OpeningAccessClaim(
        kind="opening_access",
        status=OpeningStatus.OPEN if spans else OpeningStatus.CLOSED,
        open_intervals=tuple(OpenInterval(opens_at=o, closes_at=c) for o, c in spans),
    )
    return MapsOpening(claim=claim, applies_from=start, applies_until=end)


def _lat_lng(point: Location) -> dict[str, object]:
    return {"latLng": {"latitude": point.latitude, "longitude": point.longitude}}


def _seconds(duration: str) -> float:
    return float(duration.removesuffix("s"))


def _route(route: _Route) -> MapsRoute:
    return MapsRoute(
        duration_minutes=_minutes_up(route.duration),
        distance_meters=route.distanceMeters,
        transfers=(),
        transit=(),
    )


def _minutes_up(duration: str) -> int:
    return ceil(_seconds(duration) / 60)


def _transit_route(route: _TransitRoute) -> MapsRoute:
    """Map a transit route, rounding walks up and available transfer time down (QA5)."""
    segments: list[TransitSegment] = []
    transfers: list[TransferWalk] = []
    walk_seconds = 0.0
    previous_arrival: datetime | None = None
    for step in (step for leg in route.legs for step in leg.steps):
        if step.travelMode == "WALK":
            walk_seconds += _seconds(step.staticDuration)
        elif step.travelMode == "TRANSIT":
            details = _transit_details(step)
            stops = details.stopDetails
            if previous_arrival is not None:
                available = (stops.departureTime - previous_arrival).total_seconds()
                transfers.append(
                    TransferWalk(
                        available_minutes=floor(available / 60),
                        walk_minutes=ceil(walk_seconds / 60),
                    )
                )
            segments.append(
                TransitSegment(
                    line=_line_name(details.transitLine),
                    operator_url=_operator_url(details.transitLine),
                    board_station=stops.departureStop.name,
                    alight_station=stops.arrivalStop.name,
                )
            )
            walk_seconds = 0.0
            previous_arrival = stops.arrivalTime
    return MapsRoute(
        duration_minutes=_minutes_up(route.duration),
        distance_meters=route.distanceMeters,
        transfers=tuple(transfers),
        transit=tuple(segments),
    )


def _transit_details(step: _Step) -> _TransitDetails:
    if step.transitDetails is None:
        raise ProviderError(f"{_PROVIDER} transit step has no transitDetails")
    return step.transitDetails


def _operator_url(line: _TransitLine) -> HttpUrl | None:
    return next((agency.uri for agency in line.agencies if agency.uri is not None), None)


def _line_name(line: _TransitLine) -> str:
    name = line.name or line.nameShort
    if name is None:
        raise ProviderError(f"{_PROVIDER} transit step has no line name")
    return name
