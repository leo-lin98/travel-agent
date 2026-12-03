"""Shared retry helper for provider HTTP calls (ledger O3).

Only timeouts, connection errors, HTTP 429 and HTTP 5xx are retried, up to the policy's
attempt count, with one structured warning per retry. Errors and logs name the provider and
the status or exception type; they never carry keys, headers, URLs or bodies.
"""

import logging
import time
from typing import Annotated, Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from travel_agent.agent import ProviderError

_LOGGER: Final = logging.getLogger(__name__)


class RetryPolicy(BaseModel):
    """Explicit per-provider timeout and bounded retry settings."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_attempts: Annotated[int, Field(ge=1)]
    backoff_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Payload(BaseModel):
    """Base for provider response shapes: strict and immutable; unused fields are ignored."""

    model_config = ConfigDict(frozen=True, strict=True)


def send_with_retry(
    client: httpx.Client, request: httpx.Request, policy: RetryPolicy, provider: str
) -> httpx.Response:
    """Send ``request``, retrying transient failures; raise ``ProviderError`` otherwise."""
    failure = ""
    for attempt in range(1, policy.max_attempts + 1):
        if attempt > 1:
            _LOGGER.warning(
                "provider_retry",
                extra={"provider": provider, "attempt": attempt, "failure": failure},
            )
            time.sleep(policy.backoff_seconds * 2 ** (attempt - 2))
        try:
            response = client.send(request)
        except httpx.TransportError as error:  # includes every httpx.TimeoutException
            failure = type(error).__name__
            continue
        except httpx.RequestError as error:  # e.g. DecodingError: not transient
            raise ProviderError(f"{provider} request failed: {type(error).__name__}") from None
        status = response.status_code
        if response.is_success:
            return response
        if status != 429 and status < 500:
            raise ProviderError(f"{provider} request failed with HTTP {status}")
        failure = f"HTTP {status}"
    raise ProviderError(
        f"{provider} request failed after {policy.max_attempts} attempts: {failure}"
    )


def fetch_json[T: Payload](
    client: httpx.Client, request: httpx.Request, policy: RetryPolicy, provider: str, shape: type[T]
) -> T:
    """Send ``request`` with retries and validate its JSON body into ``shape``."""
    response = send_with_retry(client, request, policy, provider)
    try:
        return shape.model_validate_json(response.content)
    except ValidationError as error:
        raise payload_error(provider, error) from None


def payload_error(provider: str, error: ValueError) -> ProviderError:
    """Describe an unusable payload by provider and field paths, never by its values."""
    fields = (
        sorted({".".join(map(str, item["loc"])) for item in error.errors()})
        if isinstance(error, ValidationError)
        else []
    )
    return ProviderError(
        f"{provider} returned an unusable payload ({type(error).__name__}; fields: {fields})"
    )
