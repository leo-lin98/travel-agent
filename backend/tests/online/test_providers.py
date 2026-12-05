"""Phase 4 live connector checks: real provider calls that can incur API charges.

Run only by the user (decision 2026-12-02, item 5), never by agents or the default suite:
    uv run --project backend pytest backend/tests/online/test_providers.py -q \
        --junitxml=artifacts/phase-4-live.xml

Keys come only from the environment (OPENAI_API_KEY, GOOGLE_MAPS_API_KEY, TAVILY_API_KEY,
ELEVENLABS_API_KEY, and TRANSITOUS_USER_AGENT, the app name and contact Transitous's usage
policy asks for); a missing key fails its check rather than skipping it, and values are
never printed. Sockets are re-enabled for this module only. Tokyo and New York cover
places, all three route modes (Tokyo transit through Transitous, decision 2026-12-05) and
weather; speech uses a committed synthetic clip; Tavily
covers current taxi pricing and an official transit fare. Each provider call records its
latency with ``record_property`` so the JUnit report shows it.
"""

import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import httpx2
import pytest

from travel_agent.agent import (
    AgentDependencies,
    ExecutionLimits,
    MapsPlace,
    MapsRoute,
    ModelMessage,
    ModelReply,
    ProviderError,
    ToolCallReply,
    ToolSpec,
    WeatherPeriod,
    WebPage,
    run_turn,
)
from travel_agent.contracts import (
    ContinuationPayload,
    Location,
    OpeningStatus,
    TransportMode,
    TurnStatus,
)
from travel_agent.providers.elevenlabs import ElevenLabsTranscriber
from travel_agent.providers.maps import GoogleMaps
from travel_agent.providers.open_meteo import OpenMeteoWeather
from travel_agent.providers.openai_model import OpenAIResponsesModel
from travel_agent.providers.retry import RetryPolicy
from travel_agent.providers.tavily import TavilySearch
from travel_agent.providers.transitous import JapanTransitMaps, TransitousTransit

pytestmark = pytest.mark.enable_socket

OPENAI_MODEL = "gpt-6-luna"  # decision 2026-12-02 item 4 (GPT-6-Luna)
SCRIBE_MODEL = "scribe_v3"  # Scribe V3; confirm the exact ElevenLabs model_id
POLICY = RetryPolicy(timeout_seconds=30.0, max_attempts=2, backoff_seconds=1.0)
# A fare or price: a currency symbol or code, or digits next to a fare word.
PRICE = re.compile(
    r"[$¥€£]\s?\d|\d[\d,.]*\s*(?:JPY|USD|yen|dollars?)\b|\b(?:JPY|USD)\s?\d"
    r"|\d[\d,.]*\s*(?:fare|base|per)\b"
    r"|\b(?:fare|price|base)s?\b[^.\n]{0,40}?\d",
    re.IGNORECASE,
)
PLANNING_MESSAGE = (
    "I'm free from 3pm near Shibuya Station and have dinner in Ginza at 7pm. "
    "My budget is 3000 yen. Suggest something quiet."
)
SPEECH_CLIP = Path(__file__).resolve().parent.parent / "fixtures" / "synthetic_speech.wav"

type Recorder = Callable[[str, object], None]


class UtcClock:
    """The real clock, in UTC."""

    def now(self) -> datetime:
        return datetime.now(UTC)


def key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set; the live checks need it.", pytrace=False)
    return value


def timed[T](record_property: Recorder, name: str, call: Callable[[], T]) -> T:
    started = time.perf_counter()
    result = call()
    record_property(f"latency_seconds.{name}", round(time.perf_counter() - started, 3))
    return result


@pytest.fixture
def client(record_property: Recorder) -> Iterator[httpx.Client]:
    """A live client that records how many requests (retries included) went to each host."""
    calls: Counter[str] = Counter()

    def count(request: httpx.Request) -> None:
        calls[request.url.host] += 1

    with httpx.Client(event_hooks={"request": [count]}) as live:
        yield live
    for host, number in sorted(calls.items()):
        record_property(f"calls.{host}", number)


@pytest.fixture
def openai_client(record_property: Recorder) -> Iterator[httpx2.Client]:
    """The OpenAI SDK (3.x) takes an ``httpx2`` client; requests per host are recorded."""
    calls: Counter[str] = Counter()

    def count(request: httpx2.Request) -> None:
        calls[request.url.host] += 1

    with httpx2.Client(event_hooks={"request": [count]}) as live:
        yield live
    for host, number in sorted(calls.items()):
        record_property(f"calls.{host}", number)


def record_urls(record_property: Recorder, pages: tuple[WebPage, ...]) -> None:
    record_property("result_urls", json.dumps([str(page.url) for page in pages]))


def mentions_a_price(pages: tuple[WebPage, ...]) -> bool:
    return any(PRICE.search(page.content) for page in pages)


def shows_a_price_in(pages: tuple[WebPage, ...], currency_marker: str) -> bool:
    """A number right before or after the place's own currency marker, e.g. 180円 or $3."""
    marker = re.escape(currency_marker)
    return any(re.search(rf"\d\s?{marker}|{marker}\s?\d", page.content) for page in pages)


def location(label: str, latitude: float, longitude: float) -> Location:
    return Location(label=label, latitude=latitude, longitude=longitude, place_id=None)


@dataclass(frozen=True)
class City:
    name: str
    venue_query: str
    latitude_range: tuple[float, float]
    longitude_range: tuple[float, float]
    route_from: Location
    route_to: Location
    zone: str


CITIES = [
    pytest.param(
        City(
            "tokyo",
            "Tokyo National Museum",
            (35.5, 35.9),
            (139.5, 140.0),
            location("Shibuya Station", 35.658, 139.7016),
            location("Tokyo Station", 35.6812, 139.7671),
            "Asia/Tokyo",
        ),
        id="tokyo",
    ),
    pytest.param(
        City(
            "new_york",
            "The Metropolitan Museum of Art",
            (40.5, 40.95),
            (-74.3, -73.7),
            location("Grand Central Terminal", 40.7527, -73.9772),
            location("Barclays Center", 40.6826, -73.9754),
            "America/New_York",
        ),
        id="new-york",
    ),
]


def google_maps(client: httpx.Client) -> GoogleMaps:
    return GoogleMaps(
        client=client, api_key=key("GOOGLE_MAPS_API_KEY"), retry=POLICY, clock=UtcClock()
    )


def tavily(client: httpx.Client) -> TavilySearch:
    return TavilySearch(
        client=client, api_key=key("TAVILY_API_KEY"), retry=POLICY, clock=UtcClock(), max_results=10
    )


@pytest.mark.parametrize("city", CITIES)
def test_place_lookup_returns_a_named_place_with_seven_days_of_hours(
    city: City, client: httpx.Client, record_property: Recorder
) -> None:
    maps = google_maps(client)

    place = timed(record_property, "maps.find_place", lambda: maps.find_place(city.venue_query))

    assert place is not None
    assert place.label
    assert city.latitude_range[0] <= place.latitude <= city.latitude_range[1]
    assert city.longitude_range[0] <= place.longitude <= city.longitude_range[1]
    assert len(place.openings) == 7
    assert any(o.claim.status == OpeningStatus.OPEN for o in place.openings)


@pytest.mark.parametrize("mode", list(TransportMode), ids=[m.value for m in TransportMode])
@pytest.mark.parametrize("city", CITIES)
def test_routes_are_found_for_every_mode(
    city: City, mode: TransportMode, client: httpx.Client, record_property: Recorder
) -> None:
    transit = TransitousTransit(
        client=client, user_agent=key("TRANSITOUS_USER_AGENT"), retry=POLICY
    )
    maps = JapanTransitMaps(maps=google_maps(client), transit=transit)

    found = timed(
        record_property,
        f"maps.route.{mode.value}",
        lambda: maps.route(city.route_from, city.route_to, mode, city.zone),
    )

    assert found is not None
    assert found.duration_minutes > 0
    assert found.distance_meters > 0
    if mode == TransportMode.PUBLIC_TRANSIT:
        assert found.transit
        assert all(s.line and s.board_station and s.alight_station for s in found.transit)
        # Official transit fares are matched against it (decision 2026-12-05).
        assert all(s.operator_url for s in found.transit), found.transit
        assert len(found.transfers) == len(found.transit) - 1


@pytest.mark.parametrize("city", CITIES)
def test_weather_covers_the_window_hour_by_hour(
    city: City, client: httpx.Client, record_property: Recorder
) -> None:
    weather = OpenMeteoWeather(client=client, retry=POLICY, clock=UtcClock())
    start = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = start + timedelta(hours=3)

    periods = timed(
        record_property,
        "open_meteo.forecast",
        lambda: weather.forecast(city.route_from, start, end),
    )

    assert [p.applies_from for p in periods] == [start + timedelta(hours=h) for h in range(3)]
    assert all(p.applies_until - p.applies_from == timedelta(hours=1) for p in periods)
    assert {str(p.source_url) for p in periods} == {"https://open-meteo.com/"}


def test_speech_clip_is_transcribed(client: httpx.Client, record_property: Recorder) -> None:
    transcriber = ElevenLabsTranscriber(
        client=client, api_key=key("ELEVENLABS_API_KEY"), retry=POLICY, model_id=SCRIBE_MODEL
    )
    audio = SPEECH_CLIP.read_bytes()

    transcript = timed(
        record_property, "elevenlabs.transcribe", lambda: transcriber.transcribe(audio, "audio/wav")
    )

    assert "dinner" in transcript.lower()


@pytest.mark.parametrize(
    "query",
    ["current Tokyo taxi fare per km", "current New York City yellow taxi fare per mile"],
    ids=["tokyo", "new-york"],
)
def test_current_taxi_pricing_is_found(
    query: str, client: httpx.Client, record_property: Recorder
) -> None:
    search = tavily(client)

    pages = timed(record_property, "tavily.search", lambda: search.search(query))
    record_urls(record_property, pages)

    assert pages
    assert mentions_a_price(pages), [str(page.url) for page in pages]


@pytest.mark.parametrize(
    ("query", "official_domain", "currency_marker"),
    [
        # In the place's language, as the web_search tool asks (decision 2026-12-05).
        # Each case names how its place writes prices, rather than one pattern for all.
        ("東京メトロ 運賃表", "tokyometro.jp", "円"),
        ("MTA subway fare official", "mta.info", "$"),
    ],
    ids=["tokyo-metro", "mta"],
)
def test_an_official_transit_fare_page_is_found(
    query: str,
    official_domain: str,
    currency_marker: str,
    client: httpx.Client,
    record_property: Recorder,
) -> None:
    search = tavily(client)

    pages = timed(record_property, "tavily.search", lambda: search.search(query))
    record_urls(record_property, pages)

    official = [
        page
        for page in pages
        if (host := urlsplit(str(page.url)).hostname or "") == official_domain
        or host.endswith(f".{official_domain}")
    ]
    assert official, [str(page.url) for page in pages]
    assert shows_a_price_in(tuple(official), currency_marker), [str(p.url) for p in official]


class FirstReplyCapture:
    """Wraps the live model: records the loop's first call and reply, then ends the turn.

    The agent's tool specs and instructions are private to agent.py, so the test reaches
    them through the public ``run_turn``: the loop sends its real specs and history here.
    """

    def __init__(self, live: OpenAIResponsesModel, record_property: Recorder) -> None:
        self._live = live
        self._record_property = record_property
        self.tools: tuple[ToolSpec, ...] = ()
        self.reply: ModelReply | None = None

    def respond(
        self, messages: tuple[ModelMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ModelReply:
        self.tools = tools
        self.reply = timed(
            self._record_property, "openai.respond", lambda: self._live.respond(messages, tools)
        )
        raise ProviderError("live check captured the first reply; ending the turn")


class NotCalled:
    """Providers and sink for the OpenAI check; the turn ends before any tool runs."""

    def search(self, query: str) -> tuple[WebPage, ...]:
        raise AssertionError("web search must not run in the OpenAI check")

    def find_place(self, query: str) -> MapsPlace | None:
        raise AssertionError("find_place must not run in the OpenAI check")

    def route(
        self, origin: Location, destination: Location, mode: TransportMode, zone: str
    ) -> MapsRoute | None:
        raise AssertionError("route must not run in the OpenAI check")

    def forecast(
        self, point: Location, window_start: datetime, window_end: datetime
    ) -> tuple[WeatherPeriod, ...]:
        raise AssertionError("forecast must not run in the OpenAI check")

    def emit(self, status: TurnStatus) -> None:
        return None


EMPTY_CONTINUATION: dict[str, object] = {
    "schema_version": 1,
    "messages": [],
    "request": {
        "schema_version": 1,
        "gap": {"start_time": None, "start_location": None},
        "commitment": {"location": None, "time": None, "timezone": None},
        "budget": None,
        "transport_modes": [],
        "constraints": [],
        "unresolved_questions": [],
    },
}


def test_openai_model_calls_a_real_agent_tool_for_a_planning_message(
    openai_client: httpx2.Client, record_property: Recorder
) -> None:
    live = OpenAIResponsesModel(
        client=openai_client,
        api_key=key("OPENAI_API_KEY"),
        model=OPENAI_MODEL,
        timeout_seconds=60.0,
        max_retries=1,
    )
    capture = FirstReplyCapture(live, record_property)
    unused = NotCalled()
    dependencies = AgentDependencies(
        model=capture, web=unused, maps=unused, weather=unused, clock=UtcClock(), status_sink=unused
    )
    limits = ExecutionLimits(
        max_model_calls=1,
        max_tool_calls=1,
        max_candidates=1,
        max_evidence_items=1,
        max_elapsed_seconds=120.0,
    )
    start = ContinuationPayload.model_validate_json(json.dumps(EMPTY_CONTINUATION))

    run_turn(start, PLANNING_MESSAGE, "Asia/Tokyo", None, dependencies, limits)

    assert capture.tools, "the loop sent no tool specs"
    assert isinstance(capture.reply, ToolCallReply), capture.reply
    offered = {spec.name for spec in capture.tools}
    assert {call.name for call in capture.reply.calls} <= offered
