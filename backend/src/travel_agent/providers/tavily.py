"""Tavily web research connector (ledger O8)."""

from datetime import datetime
from typing import Final

import httpx
from pydantic import HttpUrl

from travel_agent.agent import Clock, WebPage
from travel_agent.providers.retry import Payload, RetryPolicy, fetch_json, payload_error

_URL: Final = "https://api.tavily.com/search"
_PROVIDER: Final = "tavily"


class _Result(Payload):
    url: HttpUrl
    title: str | None
    content: str


class _Response(Payload):
    results: tuple[_Result, ...]


class TavilySearch:
    """``WebResearchProvider`` over Tavily basic search."""

    def __init__(
        self,
        *,
        client: httpx.Client,
        api_key: str,
        retry: RetryPolicy,
        clock: Clock,
        max_results: int,
    ) -> None:
        if max_results < 1:
            raise ValueError(f"max_results {max_results} must be at least 1")
        self._client = client
        self._api_key = api_key
        self._retry = retry
        self._clock = clock
        self._max_results = max_results

    def search(self, query: str) -> tuple[WebPage, ...]:
        """Return up to ``max_results`` pages in provider order; ``()`` when none match."""
        request = self._client.build_request(
            "POST",
            _URL,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"query": query, "search_depth": "basic", "max_results": self._max_results},
            timeout=self._retry.timeout_seconds,
        )
        response = fetch_json(self._client, request, self._retry, _PROVIDER, _Response)
        try:
            return _pages(response, self._clock.now(), self._max_results)
        except ValueError as error:
            raise payload_error(_PROVIDER, error) from None


def _pages(response: _Response, retrieved_at: datetime, max_results: int) -> tuple[WebPage, ...]:
    return tuple(
        WebPage(url=r.url, title=r.title, content=r.content, retrieved_at=retrieved_at)
        for r in response.results[:max_results]
    )
