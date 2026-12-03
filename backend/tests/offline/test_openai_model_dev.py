"""Developer tests for the OpenAI connector (T3) beyond the QA acceptance file."""

import httpx2
import pytest

from travel_agent.agent import InstructionsMessage, ProviderError
from travel_agent.contracts import MAX_TEXT_CHARS
from travel_agent.providers.openai_model import OpenAIResponsesModel


def test_reply_text_beyond_the_agent_text_limit_is_a_provider_error() -> None:
    payload = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "x" * (MAX_TEXT_CHARS + 1)}],
            }
        ],
    }
    client = httpx2.Client(
        transport=httpx2.MockTransport(lambda request: httpx2.Response(200, json=payload))
    )
    model = OpenAIResponsesModel(
        client=client,
        api_key="synthetic-key",
        model="synthetic-model",
        timeout_seconds=5.0,
        max_retries=0,
    )

    with pytest.raises(ProviderError, match="^openai returned an unusable payload"):
        model.respond((InstructionsMessage(kind="instructions", text="Synthetic."),), ())


def test_a_non_json_success_body_is_a_provider_error() -> None:
    client = httpx2.Client(
        transport=httpx2.MockTransport(
            lambda request: httpx2.Response(
                200, content=b"<html>synthetic</html>", headers={"content-type": "text/html"}
            )
        )
    )
    model = OpenAIResponsesModel(
        client=client,
        api_key="synthetic-key",
        model="synthetic-model",
        timeout_seconds=5.0,
        max_retries=0,
    )

    with pytest.raises(ProviderError, match="^openai returned an unusable payload"):
        model.respond((InstructionsMessage(kind="instructions", text="Synthetic."),), ())


@pytest.mark.parametrize(
    "payload",
    [{"status": "completed"}, {"status": "completed", "output": None}],
    ids=["missing", "null"],
)
def test_a_missing_or_null_output_is_a_provider_error(payload: dict[str, object]) -> None:
    client = httpx2.Client(
        transport=httpx2.MockTransport(lambda request: httpx2.Response(200, json=payload))
    )
    model = OpenAIResponsesModel(
        client=client,
        api_key="synthetic-key",
        model="synthetic-model",
        timeout_seconds=5.0,
        max_retries=0,
    )

    with pytest.raises(ProviderError, match="^openai returned an unusable payload"):
        model.respond((InstructionsMessage(kind="instructions", text="Synthetic."),), ())
