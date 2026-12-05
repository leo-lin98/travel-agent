"""Transitous (public MOTIS) connector for public transit in Japan (decision 2026-12-05)."""

from datetime import datetime
from math import asin, ceil, cos, floor, radians, sin, sqrt
from typing import Final

import httpx
from pydantic import AwareDatetime, Field, HttpUrl

from travel_agent.agent import MapsPlace, MapsProvider, MapsRoute, ProviderError, TransitSegment
from travel_agent.contracts import Location, TransferWalk, TransportMode
from travel_agent.providers.retry import Payload, RetryPolicy, fetch_json, payload_error

_PLAN_URL: Final = "https://api.transitous.org/api/v6/plan"
_PROVIDER: Final = "transitous"
_JAPAN_ZONE: Final = "Asia/Tokyo"
_EARTH_RADIUS_METERS: Final = 6_371_000


class _Place(Payload):
    name: str
    lat: float
    lon: float


class _Leg(Payload):
    mode: str
    startTime: AwareDatetime
    endTime: AwareDatetime
    duration: int
    distance: float | None = None  # MOTIS gives it on walking legs only
    routeShortName: str | None = None
    routeLongName: str | None = None
    agencyName: str | None = None
    agencyUrl: HttpUrl | None = None
    from_: _Place = Field(alias="from")  # "from" is a Python keyword
    to: _Place


class _Itinerary(Payload):
    duration: int
    legs: tuple[_Leg, ...]


class _PlanResponse(Payload):
    itineraries: tuple[_Itinerary, ...]


class TransitousTransit:
    """Public-transit routes from the Transitous public MOTIS server.

    Its usage policy requires a User-Agent naming the app and a contact.
    """

    def __init__(self, *, client: httpx.Client, user_agent: str, retry: RetryPolicy) -> None:
        self._client = client
        self._retry = retry
        self._headers = {"User-Agent": user_agent}

    def route(self, origin: Location, destination: Location) -> MapsRoute | None:
        """Return the first itinerary, or ``None`` when Transitous finds none."""
        request = self._client.build_request(
            "GET",
            _PLAN_URL,
            # shortcut: departs "now" like the Google transit route; pass the leg's departure
            # time if Phase 5 shows later-today legs are wrong
            params={"fromPlace": _place(origin), "toPlace": _place(destination)},
            headers=self._headers,
            timeout=self._retry.timeout_seconds,
        )
        response = fetch_json(self._client, request, self._retry, _PROVIDER, _PlanResponse)
        if not response.itineraries:
            return None
        try:
            return _route(response.itineraries[0])
        except ValueError as error:
            raise payload_error(_PROVIDER, error) from None


class JapanTransitMaps:
    """``MapsProvider`` that sends public transit in Japan to Transitous, all else to ``maps``.

    Google returns no transit routes in Japan (Phase 4 live check).
    """

    def __init__(self, *, maps: MapsProvider, transit: TransitousTransit) -> None:
        self._maps = maps
        self._transit = transit

    def find_place(self, query: str) -> MapsPlace | None:
        return self._maps.find_place(query)

    def route(
        self, origin: Location, destination: Location, mode: TransportMode, zone: str
    ) -> MapsRoute | None:
        if mode == TransportMode.PUBLIC_TRANSIT and zone == _JAPAN_ZONE:
            return self._transit.route(origin, destination)
        return self._maps.route(origin, destination, mode, zone)


def _place(point: Location) -> str:
    return f"{point.latitude},{point.longitude}"


def _route(itinerary: _Itinerary) -> MapsRoute:
    """Map an itinerary, rounding walks up and available transfer time down (as Google's)."""
    segments: list[TransitSegment] = []
    transfers: list[TransferWalk] = []
    walk_seconds = 0
    previous_arrival: datetime | None = None
    for leg in itinerary.legs:
        if leg.mode == "WALK":
            walk_seconds += leg.duration
            continue
        if previous_arrival is not None:
            available = (leg.startTime - previous_arrival).total_seconds()
            transfers.append(
                TransferWalk(
                    available_minutes=floor(available / 60), walk_minutes=ceil(walk_seconds / 60)
                )
            )
        segments.append(
            TransitSegment(
                line=_line_name(leg),
                board_station=leg.from_.name,
                alight_station=leg.to.name,
                operator_url=leg.agencyUrl,
            )
        )
        walk_seconds = 0
        previous_arrival = leg.endTime
    return MapsRoute(
        duration_minutes=ceil(itinerary.duration / 60),
        distance_meters=round(sum(_leg_meters(leg) for leg in itinerary.legs)),
        transfers=tuple(transfers),
        transit=tuple(segments),
    )


def _line_name(leg: _Leg) -> str:
    """The long name when given; otherwise operator plus short name (often a trip number)."""
    if leg.routeLongName:
        return leg.routeLongName
    name = " ".join(part for part in (leg.agencyName, leg.routeShortName) if part)
    if not name:
        raise ProviderError(f"{_PROVIDER} transit leg has no line or operator name")
    return name


def _leg_meters(leg: _Leg) -> float:
    # shortcut: transit legs have no distance, so use the straight line between their stops;
    # it only feeds the selection travel score. Sum legGeometry if rankings look off.
    if leg.distance is not None:
        return leg.distance
    return _haversine_meters(leg.from_, leg.to)


def _haversine_meters(a: _Place, b: _Place) -> float:
    dlat, dlon = radians(b.lat - a.lat), radians(b.lon - a.lon)
    h = sin(dlat / 2) ** 2 + cos(radians(a.lat)) * cos(radians(b.lat)) * sin(dlon / 2) ** 2
    return 2 * _EARTH_RADIUS_METERS * asin(sqrt(h))
