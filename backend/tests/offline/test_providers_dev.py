"""Developer tests for T2 review findings (artifacts/phase-4/t2-review.md, optional items)."""

from datetime import UTC, datetime

import httpx
import pytest
from agent_doubles import ManualClock

from travel_agent.agent import ProviderError
from travel_agent.providers.retry import RetryPolicy, send_with_retry
from travel_agent.providers.tavily import TavilySearch

POLICY = RetryPolicy(timeout_seconds=5.0, max_attempts=3, backoff_seconds=0)


def test_a_non_transport_request_error_is_a_provider_error_and_not_retried() -> None:
    sent: list[httpx.Request] = []

    def undecodable(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, headers={"content-encoding": "gzip"}, content=b"not gzip")

    client = httpx.Client(transport=httpx.MockTransport(undecodable))
    request = client.build_request("GET", "https://provider.example/")

    with pytest.raises(ProviderError, match="^tavily request failed: DecodingError$") as raised:
        send_with_retry(client, request, POLICY, "tavily")

    assert len(sent) == 1
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


@pytest.mark.parametrize("max_results", [0, -1])
def test_tavily_rejects_a_max_results_below_one(max_results: int) -> None:
    with pytest.raises(ValueError, match=f"max_results {max_results}"):
        TavilySearch(
            client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))),
            api_key="synthetic-key",
            retry=POLICY,
            clock=ManualClock(datetime(2026, 11, 20, tzinfo=UTC)),
            max_results=max_results,
        )
