"""Phase 4 offline acceptance tests for the httpx provider connectors.

Expectations derive from docs/phased-development/phase-4-live-provider-tools.md (validate
into the Phase 2 contracts preserving source, location, time, units and currency; keep
provider error, empty result and unverified evidence distinct; retry only transient
failures within a bounded budget; no invented facts), docs/decisions.md 2026-12-02
(Places API hours and name, rain above 70%), ledger rulings O2-O9, and
artifacts/phase-4/interface-contract.md. Every payload is synthetic and served by
``httpx.MockTransport``; nothing opens a socket.
"""

import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest
from agent_doubles import ManualClock

from travel_agent.agent import MapsOpening, MapsPlace, MapsRoute, ProviderError
from travel_agent.api import TranscriptionError
from travel_agent.contracts import Location, OpeningStatus, TransportMode
from travel_agent.providers.elevenlabs import ElevenLabsTranscriber
from travel_agent.providers.maps import GoogleMaps
from travel_agent.providers.open_meteo import OpenMeteoWeather
from travel_agent.providers.retry import RetryPolicy
from travel_agent.providers.tavily import TavilySearch
from travel_agent.providers.transitous import JapanTransitMaps, TransitousTransit

type Doc = dict[str, object]
type Handler = Callable[[httpx.Request], httpx.Response]

KEY = "synthetic-provider-key-0000-must-not-leak"
TOKYO = ZoneInfo("Asia/Tokyo")
NEW_YORK = ZoneInfo("America/New_York")
NOW = datetime(2026, 11, 20, 5, 0, tzinfo=UTC)  # 14:00 in Tokyo
POLICY = RetryPolicy(timeout_seconds=7.5, max_attempts=3, backoff_seconds=0)
SCRIBE_MODEL = "synthetic-scribe-model"
MAX_RESULTS = 2

SEARCH = "POST https://mapstools.googleapis.com/v1:searchText"
AGENT_ROUTES = "POST https://mapstools.googleapis.com/v1:computeRoutes"
TRANSIT_ROUTES = "POST https://routes.googleapis.com/directions/v2:computeRoutes"
PLACE_ID = "ChIJsyntheticTokyoGarden001"
DETAILS = f"GET https://places.googleapis.com/v1/places/{PLACE_ID}"
TAVILY = "POST https://api.tavily.com/search"
METEO = "GET https://api.open-meteo.com/v1/forecast"
ELEVENLABS = "POST https://api.elevenlabs.io/v1/speech-to-text"
TRANSITOUS = "GET https://api.transitous.org/api/v6/plan"
USER_AGENT = "synthetic-app/0.1 (https://example.org/contact)"

AUDIO = b"RIFF-synthetic-audio-bytes"


# --- mock transport -------------------------------------------------------------------


@dataclass(frozen=True)
class Mock:
    client: httpx.Client
    requests: list[httpx.Request]

    def to(self, endpoint: str) -> list[httpx.Request]:
        return [request for request in self.requests if endpoint_of(request) == endpoint]


def endpoint_of(request: httpx.Request) -> str:
    return f"{request.method} {request.url.copy_with(query=None)}"


def mock(handlers: Mapping[str, Handler]) -> Mock:
    """Serve each endpoint from its handler; an unscripted endpoint fails the test."""
    requests: list[httpx.Request] = []

    def serve(request: httpx.Request) -> httpx.Response:
        request.read()
        requests.append(request)
        endpoint = endpoint_of(request)
        if endpoint not in handlers:
            raise AssertionError(f"unscripted request {endpoint}")
        return handlers[endpoint](request)

    return Mock(httpx.Client(transport=httpx.MockTransport(serve)), requests)


def json_reply(status: int, payload: object) -> Handler:
    return lambda request: httpx.Response(status, json=payload)


def raw_reply(status: int, content: bytes) -> Handler:
    return lambda request: httpx.Response(status, content=content)


def timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("synthetic read timeout", request=request)


def connection_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("synthetic connection refused", request=request)


def in_order(*handlers: Handler) -> Handler:
    """Answer successive requests with successive handlers; the last one repeats."""
    used: list[int] = []

    def serve(request: httpx.Request) -> httpx.Response:
        used.append(1)
        return handlers[min(len(used), len(handlers)) - 1](request)

    return serve


def body(request: httpx.Request) -> Doc:
    return json.loads(request.content)


def error_chain(error: BaseException) -> Iterator[BaseException]:
    current: BaseException | None = error
    while current is not None:
        yield current
        current = current.__cause__ or current.__context__


# --- connectors -----------------------------------------------------------------------


def location(label: str, latitude: float, longitude: float) -> Location:
    return Location(label=label, latitude=latitude, longitude=longitude, place_id=None)


ORIGIN = location("Synthetic origin", 35.658, 139.7016)
DESTINATION = location("Synthetic destination", 35.6717, 139.765)


def maps(client: httpx.Client, policy: RetryPolicy, now: datetime) -> GoogleMaps:
    return GoogleMaps(client=client, api_key=KEY, retry=policy, clock=ManualClock(now))


def tavily(client: httpx.Client, policy: RetryPolicy) -> TavilySearch:
    return TavilySearch(
        client=client, api_key=KEY, retry=policy, clock=ManualClock(NOW), max_results=MAX_RESULTS
    )


def transitous(client: httpx.Client, policy: RetryPolicy) -> TransitousTransit:
    return TransitousTransit(client=client, user_agent=USER_AGENT, retry=policy)


def meteo(client: httpx.Client, policy: RetryPolicy) -> OpenMeteoWeather:
    return OpenMeteoWeather(client=client, retry=policy, clock=ManualClock(NOW))


def elevenlabs(client: httpx.Client, policy: RetryPolicy) -> ElevenLabsTranscriber:
    return ElevenLabsTranscriber(client=client, api_key=KEY, retry=policy, model_id=SCRIBE_MODEL)


# --- synthetic payloads ---------------------------------------------------------------


def search_payload(place_id: str, latitude: float, longitude: float) -> Doc:
    return {
        "places": [
            {
                "id": place_id,
                "location": {"latitude": latitude, "longitude": longitude},
                "googleMapsLinks": {"placeUrl": f"https://maps.google.com/?cid={place_id}"},
            }
        ],
        "summary": "Synthetic AI summary that must never be parsed.",
    }


def hours_point(day: date, hour: int, minute: int) -> Doc:
    return {
        "day": day.isoweekday() % 7,
        "hour": hour,
        "minute": minute,
        "date": {"year": day.year, "month": day.month, "day": day.day},
    }


def period(opens: tuple[date, int, int], closes: tuple[date, int, int]) -> Doc:
    return {"open": hours_point(*opens), "close": hours_point(*closes)}


def details_payload(label: str, zone: str, periods: Sequence[Doc] | None) -> Doc:
    payload: Doc = {"displayName": {"text": label, "languageCode": "en"}, "timeZone": {"id": zone}}
    if periods is None:
        return payload
    return {**payload, "currentOpeningHours": {"openNow": True, "periods": list(periods)}}


def week(first: date) -> list[date]:
    return [first + timedelta(days=offset) for offset in range(7)]


TOKYO_WEEK = week(date(2026, 11, 20))
CLOSED_DAY = TOKYO_WEEK[3]
GARDEN_HOURS = [period((d, 9, 0), (d, 17, 0)) for d in TOKYO_WEEK if d != CLOSED_DAY]
TOKYO_SEARCH = search_payload(PLACE_ID, 35.6764, 139.6993)
TOKYO_DETAILS = details_payload("Synthetic Tokyo Garden", "Asia/Tokyo", GARDEN_HOURS)

WALK_ROUTE: Doc = {"routes": [{"distanceMeters": 1500, "duration": "1201s"}]}


def utc(text: str) -> str:
    return f"2026-11-20T{text}:00Z"


def walk_step(seconds: int) -> Doc:
    return {"travelMode": "WALK", "staticDuration": f"{seconds}s", "distanceMeters": 200}


def transit_step(line: Doc, board: str, alight: str, departs: str, arrives: str) -> Doc:
    return {
        "travelMode": "TRANSIT",
        "staticDuration": "900s",
        "distanceMeters": 4000,
        "transitDetails": {
            "stopDetails": {
                "departureStop": {"name": board},
                "arrivalStop": {"name": alight},
                "departureTime": utc(departs),
                "arrivalTime": utc(arrives),
            },
            "transitLine": line,
        },
    }


TRANSIT_ROUTE: Doc = {
    "routes": [
        {
            "distanceMeters": 9000,
            "duration": "2700s",
            "legs": [
                {
                    "steps": [
                        walk_step(180),
                        transit_step(
                            {
                                "name": "Synthetic Line A",
                                "nameShort": "A",
                                "agencies": [
                                    {"name": "Synthetic Op", "uri": "https://op.example.jp/"}
                                ],
                            },
                            "Alpha",
                            "Bravo",
                            "06:05",
                            "06:20",
                        ),
                        walk_step(150),
                        walk_step(90),
                        transit_step({"nameShort": "B"}, "Bravo East", "Charlie", "06:30", "06:41"),
                        walk_step(120),
                    ]
                }
            ],
        }
    ]
}


def motis_place(name: str, lat: float, lon: float) -> Doc:
    return {"name": name, "lat": lat, "lon": lon}


def motis_walk(start: str, end: str, meters: float) -> Doc:
    seconds = (datetime.fromisoformat(utc(end)) - datetime.fromisoformat(utc(start))).seconds
    return {
        "mode": "WALK",
        "startTime": utc(start),
        "endTime": utc(end),
        "duration": seconds,
        "distance": meters,
        "from": motis_place("Synthetic walk start", 35.0, 135.0),
        "to": motis_place("Synthetic walk end", 35.0, 135.0),
    }


def motis_ride(names: Doc, board: Doc, alight: Doc, start: str, end: str) -> Doc:
    seconds = (datetime.fromisoformat(utc(end)) - datetime.fromisoformat(utc(start))).seconds
    return {
        "mode": "REGIONAL_RAIL",
        "startTime": utc(start),
        "endTime": utc(end),
        "duration": seconds,
        "distance": None,
        "from": board,
        "to": alight,
        **names,
    }


ALPHA = motis_place("Alpha", 35.0, 135.0)
BRAVO = motis_place("Bravo", 35.0, 135.01)
CHARLIE = motis_place("Charlie", 35.01, 135.01)
# Shaped like the 2026-12-05 manual Transitous responses (artifacts/transitous-check/).
TRANSITOUS_PLAN: Doc = {
    "itineraries": [
        {
            "duration": 2460,
            "startTime": utc("06:00"),
            "endTime": utc("06:41"),
            "transfers": 1,
            "fareTransfers": [{"effectiveFareLegProducts": [[]]}],
            "legs": [
                motis_walk("06:00", "06:03", 200),
                motis_ride(
                    {
                        "routeShortName": "A",
                        "routeLongName": "Synthetic Line A",
                        "agencyName": "Op",
                        "agencyUrl": "https://op.example.jp/",
                    },
                    ALPHA,
                    BRAVO,
                    "06:05",
                    "06:20",
                ),
                motis_walk("06:20", "06:24", 0),
                motis_ride(
                    {
                        "routeShortName": "7220811",
                        "routeLongName": "",
                        "agencyName": "Synthetic Op",
                    },
                    BRAVO,
                    CHARLIE,
                    "06:30",
                    "06:41",
                ),
            ],
        },
        {"duration": 60, "startTime": utc("07:00"), "endTime": utc("07:01"), "legs": []},
    ]
}

TAVILY_RESULTS: Doc = {
    "query": "synthetic",
    "results": [
        {
            "title": "Synthetic Taxi Association - Fares",
            "url": "https://taxi.example.jp/fares",
            "content": "From 2026-04-01: JPY 500 base fare, then JPY 300 per km.",
            "score": 0.9,
        },
        {
            "title": "Synthetic Metro - Fares",
            "url": "https://metro.example.jp/fares",
            "content": "Alpha to Bravo: adult IC fare JPY 180.",
            "score": 0.8,
        },
        {
            "title": "Over the cap",
            "url": "https://extra.example.com/",
            "content": "A third result beyond max_results.",
            "score": 0.1,
        },
    ],
}

# Window 15:20-17:00 Tokyo = 06:20-08:00 UTC: the 06:00 and 07:00 UTC hours overlap it.
WINDOW_START = datetime(2026, 11, 20, 15, 20, tzinfo=TOKYO)
WINDOW_END = datetime(2026, 11, 20, 17, 0, tzinfo=TOKYO)
FORECAST_HOURS = ["05:00", "06:00", "07:00", "08:00", "09:00"]


def forecast_payload(times: Sequence[str], probabilities: Sequence[int | None], unit: str) -> Doc:
    return {
        "latitude": 35.66,
        "longitude": 139.7,
        "timezone": "UTC",
        "utc_offset_seconds": 0,
        "hourly_units": {"time": "iso8601", "precipitation_probability": unit},
        "hourly": {
            "time": [f"2026-11-20T{t}" for t in times],
            "precipitation_probability": list(probabilities),
        },
    }


FORECAST = forecast_payload(FORECAST_HOURS, [95, 70, 71, 10, 95], "%")


# --- shared transport behaviour (O3), per connector -----------------------------------


@dataclass(frozen=True)
class Case:
    endpoint: str
    background: Mapping[str, Handler]
    success: Handler
    mismatch: Doc
    call: Callable[[httpx.Client, RetryPolicy], object]
    error: type[Exception]
    provider: str
    key_header: str | None
    key_value: str | None


CASES = [
    pytest.param(
        Case(
            SEARCH,
            {},
            json_reply(200, {"places": []}),
            {"places": [{"id": PLACE_ID, "location": "not-an-object"}]},
            lambda c, p: maps(c, p, NOW).find_place("Synthetic Tokyo Garden"),
            ProviderError,
            "google_maps",
            "x-goog-api-key",
            KEY,
        ),
        id="maps-search",
    ),
    pytest.param(
        Case(
            DETAILS,
            {SEARCH: json_reply(200, TOKYO_SEARCH)},
            json_reply(200, TOKYO_DETAILS),
            {"displayName": 42, "timeZone": {"id": "Asia/Tokyo"}},
            lambda c, p: maps(c, p, NOW).find_place("Synthetic Tokyo Garden"),
            ProviderError,
            "google_maps",
            "x-goog-api-key",
            KEY,
        ),
        id="maps-details",
    ),
    pytest.param(
        Case(
            AGENT_ROUTES,
            {},
            json_reply(200, WALK_ROUTE),
            {"routes": [{"distanceMeters": "far", "duration": "soon"}]},
            lambda c, p: maps(c, p, NOW).route(
                ORIGIN, DESTINATION, TransportMode.WALKING, "Asia/Tokyo"
            ),
            ProviderError,
            "google_maps",
            "x-goog-api-key",
            KEY,
        ),
        id="maps-walk-route",
    ),
    pytest.param(
        Case(
            TRANSIT_ROUTES,
            {},
            json_reply(200, TRANSIT_ROUTE),
            {"routes": [{"distanceMeters": "far", "duration": "soon"}]},
            lambda c, p: maps(c, p, NOW).route(
                ORIGIN, DESTINATION, TransportMode.PUBLIC_TRANSIT, "Asia/Tokyo"
            ),
            ProviderError,
            "google_maps",
            "x-goog-api-key",
            KEY,
        ),
        id="maps-transit-route",
    ),
    pytest.param(
        Case(
            TRANSITOUS,
            {},
            json_reply(200, TRANSITOUS_PLAN),
            {"itineraries": [{"duration": "long", "legs": []}]},
            lambda c, p: transitous(c, p).route(ORIGIN, DESTINATION),
            ProviderError,
            "transitous",
            None,
            None,
        ),
        id="transitous-route",
    ),
    pytest.param(
        Case(
            TAVILY,
            {},
            json_reply(200, TAVILY_RESULTS),
            {"results": "none"},
            lambda c, p: tavily(c, p).search("Tokyo taxi fare per km"),
            ProviderError,
            "tavily",
            "authorization",
            f"Bearer {KEY}",
        ),
        id="tavily",
    ),
    pytest.param(
        Case(
            METEO,
            {},
            json_reply(200, FORECAST),
            {"hourly": {"time": "not-a-list"}},
            lambda c, p: meteo(c, p).forecast(ORIGIN, WINDOW_START, WINDOW_END),
            ProviderError,
            "open_meteo",
            None,
            None,
        ),
        id="open-meteo",
    ),
    pytest.param(
        Case(
            ELEVENLABS,
            {},
            json_reply(200, {"language_code": "en", "text": "Synthetic transcript."}),
            {"language_code": "en", "words": []},
            lambda c, p: elevenlabs(c, p).transcribe(AUDIO, "audio/wav"),
            TranscriptionError,
            "elevenlabs",
            "xi-api-key",
            KEY,
        ),
        id="elevenlabs",
    ),
]


def run_case(case: Case, failing: Handler, policy: RetryPolicy) -> tuple[Mock, BaseException]:
    transport = mock({**case.background, case.endpoint: failing})
    with pytest.raises(case.error) as raised:
        case.call(transport.client, policy)
    return transport, raised.value


def chain_text(error: BaseException) -> str:
    return " ".join(f"{type(item).__name__} {item}" for item in error_chain(error))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_status_is_retried_up_to_the_attempt_limit(case: Case, status: int) -> None:
    transport, error = run_case(case, json_reply(status, {"error": "synthetic"}), POLICY)

    assert len(transport.to(case.endpoint)) == POLICY.max_attempts
    assert case.provider in chain_text(error)
    assert str(status) in chain_text(error)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("failure", [timeout, connection_error], ids=["timeout", "connect"])
def test_timeouts_and_connection_errors_are_retried_then_raised(
    case: Case, failure: Handler
) -> None:
    transport, error = run_case(case, failure, POLICY)

    assert len(transport.to(case.endpoint)) == POLICY.max_attempts
    assert case.provider in chain_text(error)


@pytest.mark.parametrize("case", CASES)
def test_a_transient_failure_then_success_returns_the_result(case: Case) -> None:
    transport = mock(
        {**case.background, case.endpoint: in_order(json_reply(503, {}), case.success)}
    )

    case.call(transport.client, POLICY)

    assert len(transport.to(case.endpoint)) == 2


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_other_client_errors_are_not_retried(case: Case, status: int) -> None:
    transport, error = run_case(case, json_reply(status, {"error": "synthetic"}), POLICY)

    assert len(transport.to(case.endpoint)) == 1
    assert str(status) in chain_text(error)


@pytest.mark.parametrize("case", CASES)
def test_malformed_json_is_an_error_and_not_retried(case: Case) -> None:
    transport, _ = run_case(case, raw_reply(200, b"{not json"), POLICY)

    assert len(transport.to(case.endpoint)) == 1


@pytest.mark.parametrize("case", CASES)
def test_schema_mismatch_is_an_error_not_invented_data(case: Case) -> None:
    transport, _ = run_case(case, json_reply(200, case.mismatch), POLICY)

    assert len(transport.to(case.endpoint)) == 1


@pytest.mark.parametrize("case", CASES)
def test_each_retry_logs_one_warning(case: Case, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    run_case(case, json_reply(503, {}), POLICY)

    warnings = [
        record
        for record in caplog.records
        if record.name.startswith("travel_agent.providers") and record.levelno == logging.WARNING
    ]
    assert len(warnings) == POLICY.max_attempts - 1


@pytest.mark.parametrize("case", CASES)
def test_the_key_is_sent_in_a_header_and_never_logged_or_raised(
    case: Case, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    transport, error = run_case(case, json_reply(500, {"error": f"echo {KEY}"}), POLICY)

    assert KEY not in chain_text(error)
    assert KEY not in caplog.text
    assert all(KEY not in str(vars(record)) for record in caplog.records)
    for request in transport.requests:
        assert KEY not in str(request.url)
        if case.key_header is not None:
            assert request.headers[case.key_header] == case.key_value


@pytest.mark.parametrize("case", CASES)
def test_requests_use_the_configured_timeout(case: Case) -> None:
    transport = mock({**case.background, case.endpoint: case.success})

    case.call(transport.client, POLICY)

    timeouts = [request.extensions["timeout"] for request in transport.requests]
    assert timeouts and all(t["read"] == POLICY.timeout_seconds for t in timeouts)


def test_a_single_attempt_policy_does_not_retry() -> None:
    single = RetryPolicy(timeout_seconds=7.5, max_attempts=1, backoff_seconds=0)
    transport = mock({TAVILY: json_reply(503, {})})

    with pytest.raises(ProviderError):
        tavily(transport.client, single).search("anything")

    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    "fields",
    [
        {"timeout_seconds": 0, "max_attempts": 1, "backoff_seconds": 0},
        {"timeout_seconds": 1.0, "max_attempts": 0, "backoff_seconds": 0},
        {"timeout_seconds": 1.0, "max_attempts": 1, "backoff_seconds": -1},
    ],
    ids=["zero-timeout", "zero-attempts", "negative-backoff"],
)
def test_retry_policy_rejects_unbounded_or_invalid_settings(fields: Doc) -> None:
    with pytest.raises(ValueError):
        RetryPolicy.model_validate(fields)


# --- Google Maps: place lookup (O4, U1, U2) -------------------------------------------


def find_place_with(details: Doc, now: datetime) -> tuple[MapsPlace | None, Mock]:
    transport = mock({SEARCH: json_reply(200, TOKYO_SEARCH), DETAILS: json_reply(200, details)})
    place = maps(transport.client, POLICY, now).find_place("Synthetic Tokyo Garden")
    return place, transport


def test_find_place_maps_agent_tools_search_and_places_details() -> None:
    place, transport = find_place_with(TOKYO_DETAILS, NOW)

    assert place is not None
    assert place.place_id == PLACE_ID
    assert place.label == "Synthetic Tokyo Garden"
    assert (place.latitude, place.longitude) == (35.6764, 139.6993)
    assert str(place.maps_url) == f"https://maps.google.com/?cid={PLACE_ID}"
    assert place.retrieved_at == NOW
    (search,) = transport.to(SEARCH)
    assert body(search)["textQuery"] == "Synthetic Tokyo Garden"
    (details,) = transport.to(DETAILS)
    mask = set(details.headers["x-goog-fieldmask"].split(","))
    assert mask == {"displayName", "currentOpeningHours", "timeZone"}


@pytest.mark.parametrize("payload", [{}, {"places": []}], ids=["empty-object", "no-places"])
def test_no_place_found_is_none_not_an_error(payload: Doc) -> None:
    transport = mock({SEARCH: json_reply(200, payload)})

    place = maps(transport.client, POLICY, NOW).find_place("Nowhere in particular")

    assert place is None
    assert transport.to(DETAILS) == []


def day_bounds(day: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime(day.year, day.month, day.day, tzinfo=zone)
    following = day + timedelta(days=1)
    return start, datetime(following.year, following.month, following.day, tzinfo=zone)


def at(day: date, hour: int, minute: int, zone: ZoneInfo) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)


def intervals(opening: MapsOpening) -> list[tuple[datetime, datetime]]:
    return [(i.opens_at, i.closes_at) for i in opening.claim.open_intervals]


def test_openings_cover_seven_local_days_with_a_closed_day() -> None:
    place, _ = find_place_with(TOKYO_DETAILS, NOW)

    assert place is not None
    assert len(place.openings) == 7
    for day, opening in zip(TOKYO_WEEK, place.openings, strict=True):
        assert (opening.applies_from, opening.applies_until) == day_bounds(day, TOKYO)
        if day == CLOSED_DAY:
            assert opening.claim.status == OpeningStatus.CLOSED
            assert opening.claim.open_intervals == ()
        else:
            assert opening.claim.status == OpeningStatus.OPEN
            assert intervals(opening) == [(at(day, 9, 0, TOKYO), at(day, 17, 0, TOKYO))]


def test_openings_start_on_the_local_date_in_the_place_timezone() -> None:
    """03:00 UTC on 20 Nov is still 19 Nov in New York; hours are New York wall time."""
    now = datetime(2026, 11, 20, 3, 0, tzinfo=UTC)
    ny_week = week(date(2026, 11, 19))
    details = details_payload(
        "Synthetic NY Museum",
        "America/New_York",
        [period((d, 10, 0), (d, 18, 0)) for d in ny_week],
    )

    place, _ = find_place_with(details, now)

    assert place is not None
    assert [o.applies_from for o in place.openings] == [day_bounds(d, NEW_YORK)[0] for d in ny_week]
    first = place.openings[0]
    assert intervals(first) == [
        (datetime(2026, 11, 19, 15, 0, tzinfo=UTC), datetime(2026, 11, 19, 23, 0, tzinfo=UTC))
    ]


def test_an_overnight_period_is_split_at_local_midnight() -> None:
    bar_hours = [period((d, 18, 0), (d + timedelta(days=1), 2, 0)) for d in TOKYO_WEEK]
    details = details_payload("Synthetic Night Bar", "Asia/Tokyo", bar_hours)

    place, _ = find_place_with(details, NOW)

    assert place is not None
    d0, d1 = TOKYO_WEEK[0], TOKYO_WEEK[1]
    assert intervals(place.openings[0]) == [(at(d0, 18, 0, TOKYO), day_bounds(d0, TOKYO)[1])]
    assert sorted(intervals(place.openings[1])) == [
        (day_bounds(d1, TOKYO)[0], at(d1, 2, 0, TOKYO)),
        (at(d1, 18, 0, TOKYO), day_bounds(d1, TOKYO)[1]),
    ]


def test_a_period_without_close_means_open_all_day_every_day() -> None:
    always = details_payload(
        "Synthetic 24h Shrine", "Asia/Tokyo", [{"open": {"day": 0, "hour": 0, "minute": 0}}]
    )

    place, _ = find_place_with(always, NOW)

    assert place is not None
    assert len(place.openings) == 7
    for day, opening in zip(TOKYO_WEEK, place.openings, strict=True):
        assert opening.claim.status == OpeningStatus.OPEN
        assert intervals(opening) == [day_bounds(day, TOKYO)]


def test_no_opening_hours_gives_no_openings_rather_than_closed() -> None:
    place, _ = find_place_with(details_payload("Synthetic Plaza", "Asia/Tokyo", None), NOW)

    assert place is not None
    assert place.openings == ()


def test_an_outing_window_overlaps_exactly_one_opening_day() -> None:
    """A same-day outing (15:00-18:45 Tokyo) must not meet two Maps claims (no conflict)."""
    place, _ = find_place_with(TOKYO_DETAILS, NOW)
    outing_start, outing_end = at(TOKYO_WEEK[0], 15, 0, TOKYO), at(TOKYO_WEEK[0], 18, 45, TOKYO)

    assert place is not None
    overlapping = [
        o
        for o in place.openings
        if o.applies_from <= outing_end and o.applies_until >= outing_start
    ]
    assert len(overlapping) == 1
    assert intervals(overlapping[0]) == [
        (at(TOKYO_WEEK[0], 9, 0, TOKYO), at(TOKYO_WEEK[0], 17, 0, TOKYO))
    ]


def without_zeros(point: Doc) -> Doc:
    """proto3 JSON omits zero-valued fields such as ``hour``, ``minute`` and Sunday's ``day``."""
    return {name: value for name, value in point.items() if value != 0}


def test_omitted_zero_hour_minute_and_day_are_read_as_zero() -> None:
    """Midnight opening (hour and minute omitted), 17:00 close (minute omitted), and the
    Sunday in the week (day omitted) all parse; only a missing date is an error."""
    hours: list[Doc] = [
        {
            "open": without_zeros(hours_point(d, 0, 0)),
            "close": without_zeros(hours_point(d, 17, 0)),
        }
        for d in TOKYO_WEEK
    ]
    assert any(d.isoweekday() == 7 for d in TOKYO_WEEK)  # Sunday: "day" is omitted
    details = details_payload("Synthetic Early Market", "Asia/Tokyo", hours)

    place, _ = find_place_with(details, NOW)

    assert place is not None
    for day, opening in zip(TOKYO_WEEK, place.openings, strict=True):
        assert opening.claim.status == OpeningStatus.OPEN
        assert intervals(opening) == [(day_bounds(day, TOKYO)[0], at(day, 17, 0, TOKYO))]


@pytest.mark.parametrize(
    "open_point",
    [{"day": 0}, {}],
    ids=["hour-minute-omitted", "all-omitted"],
)
def test_an_always_open_period_with_omitted_zeros_is_open_all_day(open_point: Doc) -> None:
    always = details_payload("Synthetic 24h Shrine", "Asia/Tokyo", [{"open": open_point}])

    place, _ = find_place_with(always, NOW)

    assert place is not None
    assert len(place.openings) == 7
    for day, opening in zip(TOKYO_WEEK, place.openings, strict=True):
        assert intervals(opening) == [day_bounds(day, TOKYO)]


def test_an_hours_point_without_a_date_is_an_error() -> None:
    undated: Doc = {"open": {"day": 5, "hour": 9, "minute": 0}, "close": {"day": 5, "hour": 17}}
    details = details_payload("Synthetic Garden", "Asia/Tokyo", [undated])

    with pytest.raises(ProviderError):
        find_place_with(details, NOW)


# --- Google Maps: routes (O6) ---------------------------------------------------------


def lat_lng(document: Doc, end: str) -> tuple[float, float]:
    """Routes API (directions/v2) waypoint: ``{"location": {"latLng": ...}}``."""
    point = json.loads(json.dumps(document[end]))["location"]["latLng"]
    return point["latitude"], point["longitude"]


def flat_lat_lng(document: Doc, end: str) -> tuple[float, float]:
    """Agent tools ``v1:computeRoutes`` waypoint: ``{"latLng": ...}`` (QA1 ruling)."""
    point = json.loads(json.dumps(document[end]))["latLng"]
    return point["latitude"], point["longitude"]


def route_once(endpoint: str, payload: Doc, mode: TransportMode) -> tuple[MapsRoute | None, Mock]:
    transport = mock({endpoint: json_reply(200, payload)})
    found = maps(transport.client, POLICY, NOW).route(ORIGIN, DESTINATION, mode, "Asia/Tokyo")
    return found, transport


@pytest.mark.parametrize(
    ("mode", "travel_mode"),
    [(TransportMode.WALKING, "WALK"), (TransportMode.TAXI_RIDESHARE, "DRIVE")],
    ids=["walking", "taxi"],
)
def test_walking_and_taxi_routes_use_agent_tools(mode: TransportMode, travel_mode: str) -> None:
    found, transport = route_once(AGENT_ROUTES, WALK_ROUTE, mode)

    assert found == MapsRoute(duration_minutes=21, distance_meters=1500, transfers=(), transit=())
    (request,) = transport.requests
    sent = body(request)
    assert sent["travelMode"] == travel_mode
    assert flat_lat_lng(sent, "origin") == (ORIGIN.latitude, ORIGIN.longitude)
    assert flat_lat_lng(sent, "destination") == (DESTINATION.latitude, DESTINATION.longitude)


def test_transit_route_builds_segments_and_transfer_walks_from_steps() -> None:
    found, transport = route_once(TRANSIT_ROUTES, TRANSIT_ROUTE, TransportMode.PUBLIC_TRANSIT)

    assert found is not None
    assert (found.duration_minutes, found.distance_meters) == (45, 9000)
    assert [(s.line, s.board_station, s.alight_station) for s in found.transit] == [
        ("Synthetic Line A", "Alpha", "Bravo"),
        ("B", "Bravo East", "Charlie"),
    ]
    # The operator website, when the line names one (decision 2026-12-05).
    assert [s.operator_url and str(s.operator_url) for s in found.transit] == [
        "https://op.example.jp/",
        None,
    ]
    # 06:20 arrival to 06:30 departure allows 10 minutes; 150 s + 90 s of walking needs 4.
    assert [(t.available_minutes, t.walk_minutes) for t in found.transfers] == [(10, 4)]
    (request,) = transport.requests
    assert body(request)["travelMode"] == "TRANSIT"
    assert lat_lng(body(request), "origin") == (ORIGIN.latitude, ORIGIN.longitude)
    assert lat_lng(body(request), "destination") == (DESTINATION.latitude, DESTINATION.longitude)
    mask = set(request.headers["x-goog-fieldmask"].split(","))
    assert {
        "routes.duration",
        "routes.distanceMeters",
        "routes.legs.steps.travelMode",
        "routes.legs.steps.staticDuration",
        "routes.legs.steps.transitDetails",
    } <= mask


@pytest.mark.parametrize("payload", [{}, {"routes": []}], ids=["empty-object", "no-routes"])
@pytest.mark.parametrize(
    ("endpoint", "mode"),
    [
        (AGENT_ROUTES, TransportMode.WALKING),
        (AGENT_ROUTES, TransportMode.TAXI_RIDESHARE),
        (TRANSIT_ROUTES, TransportMode.PUBLIC_TRANSIT),
    ],
    ids=["walking", "taxi", "transit"],
)
def test_no_route_is_none_not_an_error(endpoint: str, mode: TransportMode, payload: Doc) -> None:
    found, _ = route_once(endpoint, payload, mode)

    assert found is None


def test_a_transit_step_without_details_is_an_error() -> None:
    broken: Doc = {
        "routes": [
            {
                "distanceMeters": 4000,
                "duration": "900s",
                "legs": [{"steps": [{"travelMode": "TRANSIT", "staticDuration": "900s"}]}],
            }
        ]
    }

    with pytest.raises(ProviderError):
        route_once(TRANSIT_ROUTES, broken, TransportMode.PUBLIC_TRANSIT)


# --- Transitous: public transit in Japan (decision 2026-12-05) -----------------------


def test_transitous_route_builds_segments_transfers_and_distance_from_the_first_itinerary() -> None:
    transport = mock({TRANSITOUS: json_reply(200, TRANSITOUS_PLAN)})

    found = transitous(transport.client, POLICY).route(ORIGIN, DESTINATION)

    assert found is not None
    assert found.duration_minutes == 41
    # A long name is used as is; without one, the operator plus the short name.
    assert [(s.line, s.board_station, s.alight_station) for s in found.transit] == [
        ("Synthetic Line A", "Alpha", "Bravo"),
        ("Synthetic Op 7220811", "Bravo", "Charlie"),
    ]
    # The feed's agencyUrl is the operator website (decision 2026-12-05).
    assert [s.operator_url and str(s.operator_url) for s in found.transit] == [
        "https://op.example.jp/",
        None,
    ]
    # 06:20 arrival to 06:30 departure allows 10 minutes; the 4-minute walk needs 4.
    assert [(t.available_minutes, t.walk_minutes) for t in found.transfers] == [(10, 4)]
    # Walks carry their own distance; rides use the straight line between stops
    # (0.01 degrees of longitude at 35 N is about 911 m; of latitude about 1112 m).
    assert 200 + 911 + 1112 - 5 <= found.distance_meters <= 200 + 911 + 1112 + 5
    (request,) = transport.requests
    assert request.url.params["fromPlace"] == f"{ORIGIN.latitude},{ORIGIN.longitude}"
    assert request.url.params["toPlace"] == f"{DESTINATION.latitude},{DESTINATION.longitude}"
    assert request.headers["user-agent"] == USER_AGENT


@pytest.mark.parametrize("payload", [{"itineraries": []}], ids=["no-itineraries"])
def test_no_transitous_itinerary_is_none_not_an_error(payload: Doc) -> None:
    transport = mock({TRANSITOUS: json_reply(200, payload)})

    assert transitous(transport.client, POLICY).route(ORIGIN, DESTINATION) is None


def test_a_transitous_ride_without_any_name_is_an_error() -> None:
    unnamed = motis_ride({"routeLongName": ""}, ALPHA, BRAVO, "06:05", "06:20")
    payload: Doc = {"itineraries": [{"duration": 900, "legs": [unnamed]}]}
    transport = mock({TRANSITOUS: json_reply(200, payload)})

    with pytest.raises(ProviderError):
        transitous(transport.client, POLICY).route(ORIGIN, DESTINATION)


def test_a_used_up_transitous_quota_is_a_provider_error() -> None:
    transport = mock({TRANSITOUS: json_reply(403, {"error": "quota"})})

    with pytest.raises(ProviderError):
        transitous(transport.client, POLICY).route(ORIGIN, DESTINATION)


@pytest.mark.parametrize(
    ("mode", "zone", "expected"),
    [
        (TransportMode.PUBLIC_TRANSIT, "Asia/Tokyo", TRANSITOUS),
        (TransportMode.PUBLIC_TRANSIT, "America/New_York", TRANSIT_ROUTES),
        (TransportMode.WALKING, "Asia/Tokyo", AGENT_ROUTES),
    ],
    ids=["tokyo-transit", "new-york-transit", "tokyo-walking"],
)
def test_only_public_transit_in_japan_goes_to_transitous(
    mode: TransportMode, zone: str, expected: str
) -> None:
    transport = mock(
        {
            TRANSITOUS: json_reply(200, TRANSITOUS_PLAN),
            TRANSIT_ROUTES: json_reply(200, TRANSIT_ROUTE),
            AGENT_ROUTES: json_reply(200, WALK_ROUTE),
        }
    )
    routing = JapanTransitMaps(
        maps=maps(transport.client, POLICY, NOW), transit=transitous(transport.client, POLICY)
    )

    assert routing.route(ORIGIN, DESTINATION, mode, zone) is not None
    assert [endpoint_of(request) for request in transport.requests] == [expected]


# --- Tavily (O8) ----------------------------------------------------------------------


def test_tavily_results_become_web_pages_capped_at_max_results() -> None:
    transport = mock({TAVILY: json_reply(200, TAVILY_RESULTS)})

    pages = tavily(transport.client, POLICY).search("Tokyo taxi fare per km")

    assert [(str(p.url), p.title, p.content) for p in pages] == [
        (
            "https://taxi.example.jp/fares",
            "Synthetic Taxi Association - Fares",
            "From 2026-04-01: JPY 500 base fare, then JPY 300 per km.",
        ),
        (
            "https://metro.example.jp/fares",
            "Synthetic Metro - Fares",
            "Alpha to Bravo: adult IC fare JPY 180.",
        ),
    ]
    assert all(p.retrieved_at == NOW for p in pages)
    sent = body(transport.requests[0])
    assert sent["query"] == "Tokyo taxi fare per km"
    assert sent["search_depth"] == "basic"
    assert sent["max_results"] == MAX_RESULTS


def test_tavily_no_results_is_empty_not_an_error() -> None:
    transport = mock({TAVILY: json_reply(200, {"query": "q", "results": []})})

    assert tavily(transport.client, POLICY).search("nothing matches") == ()


def test_tavily_response_without_results_is_an_error() -> None:
    transport = mock({TAVILY: json_reply(200, {"query": "q"})})

    with pytest.raises(ProviderError):
        tavily(transport.client, POLICY).search("q")


# --- Open-Meteo (O7, U3) --------------------------------------------------------------


def forecast_with(payload: Doc) -> tuple[list[tuple[datetime, datetime, bool]], Mock]:
    transport = mock({METEO: json_reply(200, payload)})
    periods = meteo(transport.client, POLICY).forecast(ORIGIN, WINDOW_START, WINDOW_END)
    return [(p.applies_from, p.applies_until, p.rain) for p in periods], transport


def test_forecast_hours_align_to_the_window_and_rain_is_above_70_percent() -> None:
    periods, transport = forecast_with(FORECAST)

    hour = timedelta(hours=1)
    six, seven = datetime(2026, 11, 20, 6, tzinfo=UTC), datetime(2026, 11, 20, 7, tzinfo=UTC)
    # 05:00 and 08:00 UTC fall outside 06:20-08:00 UTC; 70% is not rain, 71% is.
    assert periods == [(six, six + hour, False), (seven, seven + hour, True)]
    params = transport.requests[0].url.params
    assert (float(params["latitude"]), float(params["longitude"])) == (35.658, 139.7016)
    assert "precipitation_probability" in params["hourly"].split(",")
    assert params["timezone"] == "UTC"


def test_forecast_asks_for_yesterday_so_a_window_from_before_utc_midnight_is_covered() -> None:
    _, transport = forecast_with(FORECAST)

    assert transport.requests[0].url.params["past_days"] == "1"


def test_forecast_periods_carry_source_and_retrieval_time() -> None:
    transport = mock({METEO: json_reply(200, FORECAST)})

    periods = meteo(transport.client, POLICY).forecast(ORIGIN, WINDOW_START, WINDOW_END)

    assert {str(p.source_url) for p in periods} == {"https://open-meteo.com/"}
    assert all(p.retrieved_at == NOW for p in periods)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            forecast_payload(["05:00", "06:00", "08:00"], [10, 10, 10], "%"), id="missing-hour"
        ),
        pytest.param(forecast_payload(FORECAST_HOURS, [10, 10, None, 10, 10], "%"), id="null"),
        pytest.param(forecast_payload(FORECAST_HOURS, [10, 10, 10, 10, 10], "mm"), id="units"),
    ],
)
def test_forecast_gaps_and_unit_mismatches_are_errors(payload: Doc) -> None:
    with pytest.raises(ProviderError):
        forecast_with(payload)


# --- ElevenLabs (O9, U4) --------------------------------------------------------------


def test_transcriber_sends_the_clip_and_model_and_returns_the_text() -> None:
    transport = mock({ELEVENLABS: json_reply(200, {"language_code": "en", "text": "Hello."})})

    transcript = elevenlabs(transport.client, POLICY).transcribe(AUDIO, "audio/wav")

    assert transcript == "Hello."
    (request,) = transport.requests
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'name="model_id"' in request.content
    assert SCRIBE_MODEL.encode() in request.content
    assert b'name="file"' in request.content
    assert AUDIO in request.content
