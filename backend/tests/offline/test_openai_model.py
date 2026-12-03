"""Phase 4 offline acceptance tests for the OpenAI Responses ``AgentModel`` connector.

Expectations derive from docs/decisions.md (2026-11-18 typed model protocol: raw tool calls
or final text, Python parses arguments; 2026-12-02 model choice), docs/architecture.md
(Provider Retention: ``store: false``; prompt safety), ledger rulings O2, O10, O12 and O13
(the OpenAI SDK owns retries), and artifacts/phase-4/interface-contract.md section 3.5.
All payloads are synthetic and served by ``httpx2.MockTransport`` through the SDK's
``http_client``.
"""

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx2
import pytest

from travel_agent.agent import (
    ConversationMessage,
    DatetimeObservation,
    DeviceLocationMessage,
    InstructionsMessage,
    LoopNoticeMessage,
    ModelMessage,
    ProviderError,
    RequestMessage,
    TextReply,
    ToolCall,
    ToolCallReply,
    ToolCallsMessage,
    ToolResultMessage,
    ToolSpec,
)
from travel_agent.contracts import ChatMessage, ChatRole, Location, PlanningRequest
from travel_agent.providers.openai_model import OpenAIResponsesModel

type Doc = dict[str, object]
type Handler = Callable[[httpx2.Request], httpx2.Response]

KEY = "sk-synthetic-openai-key-0000-must-not-leak"
MODEL = "GPT-6-Luna"
RESPONSES = "POST https://api.openai.com/v1/responses"
TIMEOUT_SECONDS = 12.5
FAST_RETRY = {"retry-after-ms": "1"}

INSTRUCTIONS = "Synthetic standing instructions for the planner."
USER_TEXT = "Synthetic user message: I have dinner in Ginza at 7pm."
ASSISTANT_TEXT = "Synthetic assistant reply: where are you starting?"
DEVICE_LABEL = "Synthetic shared device position"
NOTICE_TEXT = "Synthetic loop notice: act through a tool."
FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

TOOLS = (
    ToolSpec(
        name="get_datetime",
        description="Get the current date and time.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
)
EARLIER_CALL = ToolCall(call_id="call-earlier", name="get_datetime", arguments="{}")
EARLIER_RESULT = DatetimeObservation(
    kind="datetime",
    now=datetime(2026, 11, 20, 14, 0, tzinfo=ZoneInfo("Asia/Tokyo")),
    timezone="Asia/Tokyo",
)


def history() -> tuple[ModelMessage, ...]:
    request = PlanningRequest.model_validate_json(
        (FIXTURES / "planning_request.json").read_text(encoding="utf-8")
    )
    return (
        InstructionsMessage(kind="instructions", text=INSTRUCTIONS),
        ConversationMessage(
            kind="conversation", message=ChatMessage(role=ChatRole.USER, text=USER_TEXT)
        ),
        ConversationMessage(
            kind="conversation", message=ChatMessage(role=ChatRole.ASSISTANT, text=ASSISTANT_TEXT)
        ),
        RequestMessage(kind="request", request=request),
        DeviceLocationMessage(
            kind="device_location",
            location=Location(
                label=DEVICE_LABEL, latitude=35.658, longitude=139.7016, place_id=None
            ),
        ),
        LoopNoticeMessage(kind="loop_notice", code="no_action", message=NOTICE_TEXT),
        ToolCallsMessage(kind="tool_calls", calls=(EARLIER_CALL,)),
        ToolResultMessage(
            kind="tool_result",
            call_id="call-earlier",
            tool_name="get_datetime",
            result=EARLIER_RESULT,
        ),
    )


# --- transport ------------------------------------------------------------------------


@dataclass(frozen=True)
class Mock:
    client: httpx2.Client
    requests: list[httpx2.Request]


def mock(handler: Handler) -> Mock:
    requests: list[httpx2.Request] = []

    def serve(request: httpx2.Request) -> httpx2.Response:
        request.read()
        requests.append(request)
        endpoint = f"{request.method} {request.url.copy_with(query=None)}"
        if endpoint != RESPONSES:
            raise AssertionError(f"unscripted request {endpoint}")
        return handler(request)

    return Mock(httpx2.Client(transport=httpx2.MockTransport(serve)), requests)


def model(client: httpx2.Client, max_retries: int) -> OpenAIResponsesModel:
    """``max_retries`` retries after the first attempt (SDK semantics, O13)."""
    return OpenAIResponsesModel(
        client=client,
        api_key=KEY,
        model=MODEL,
        timeout_seconds=TIMEOUT_SECONDS,
        max_retries=max_retries,
    )


def response_payload(status: str, output: Sequence[Doc]) -> Doc:
    return {
        "id": "resp_synthetic",
        "object": "response",
        "created_at": 1795000000,
        "status": status,
        "model": MODEL,
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "top_p": 1.0,
        "store": False,
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 15,
        },
    }


def function_call(item_id: str, call_id: str, name: str, arguments: str) -> Doc:
    return {
        "type": "function_call",
        "id": item_id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def message(text: str) -> Doc:
    return {
        "type": "message",
        "id": "msg_synthetic",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


REASONING: Doc = {"type": "reasoning", "id": "rs_synthetic", "summary": []}
TOOL_CALLS = response_payload(
    "completed",
    [
        REASONING,
        function_call("fc_1", "call-1", "find_place", '{"query": "Synthetic Garden"}'),
        function_call("fc_2", "call-2", "get_datetime", "{}"),
    ],
)


def ok(payload: Doc) -> Handler:
    return lambda request: httpx2.Response(200, json=payload)


def respond_with(payload: Doc) -> tuple[ToolCallReply | TextReply, Mock]:
    transport = mock(ok(payload))
    reply = model(transport.client, 1).respond(history(), TOOLS)
    return reply, transport


def sent(transport: Mock) -> Doc:
    (request,) = transport.requests
    return json.loads(request.content)


def item_text(item: Doc) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    return json.dumps(content)


def input_items(transport: Mock) -> list[Doc]:
    return json.loads(json.dumps(sent(transport)["input"]))


# --- request --------------------------------------------------------------------------


def test_request_names_the_explicit_model_and_disables_storage() -> None:
    _, transport = respond_with(TOOL_CALLS)

    body = sent(transport)
    assert body["model"] == MODEL
    assert body["store"] is False
    (request,) = transport.requests
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.extensions["timeout"]["read"] == TIMEOUT_SECONDS


def test_the_endpoint_ignores_an_openai_base_url_in_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK reads OPENAI_BASE_URL; the connector must still call the official endpoint."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://dummy.invalid/v1")

    _, transport = respond_with(TOOL_CALLS)

    (request,) = transport.requests
    assert str(request.url.copy_with(query=None)) == "https://api.openai.com/v1/responses"


def test_tool_specs_are_sent_as_function_tools() -> None:
    _, transport = respond_with(TOOL_CALLS)

    tools = json.loads(json.dumps(sent(transport)["tools"]))
    assert [(t["type"], t["name"], t["description"], t["parameters"]) for t in tools] == [
        ("function", spec.name, spec.description, dict(spec.parameters)) for spec in TOOLS
    ]


def test_function_tools_are_sent_with_strict_off() -> None:
    """Python validates arguments itself; the agent's oneOf/discriminator schemas would be
    rejected by strict mode (final review F3)."""
    _, transport = respond_with(TOOL_CALLS)

    tools = json.loads(json.dumps(sent(transport)["tools"]))
    assert tools
    assert all(t.get("strict") is False for t in tools)


def test_instructions_are_a_developer_item() -> None:
    _, transport = respond_with(TOOL_CALLS)

    developer = [i for i in input_items(transport) if i.get("role") == "developer"]
    assert any(INSTRUCTIONS in item_text(i) for i in developer)


def roles_by_kind(items: list[Doc]) -> dict[str, set[object]]:
    """Map each serialized history message kind (JSON content with a ``kind``) to its roles."""
    found: dict[str, set[object]] = {}
    for item in items:
        content = item.get("content")
        if not isinstance(content, str):
            continue
        try:
            parsed = json.loads(content)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "kind" in parsed:
            kind = str(json.loads(content)["kind"])
            found[kind] = found.get(kind, set()) | {item.get("role")}
    return found


def test_untrusted_request_and_device_location_are_user_items() -> None:
    """Browser-supplied context is untrusted, so it never gets developer authority."""
    _, transport = respond_with(TOOL_CALLS)

    items = input_items(transport)
    roles = roles_by_kind(items)
    assert roles["request"] == {"user"}
    assert roles["device_location"] == {"user"}
    developer = [i for i in items if i.get("role") == "developer"]
    assert not any(DEVICE_LABEL in item_text(i) for i in developer)


def test_loop_notice_is_a_developer_item() -> None:
    _, transport = respond_with(TOOL_CALLS)

    carrying = [i for i in input_items(transport) if NOTICE_TEXT in item_text(i)]
    assert carrying
    assert {i.get("role") for i in carrying} == {"developer"}


def test_user_chat_text_is_only_ever_in_user_items() -> None:
    _, transport = respond_with(TOOL_CALLS)

    carrying = [i for i in input_items(transport) if USER_TEXT in item_text(i)]
    assert carrying
    assert {i.get("role") for i in carrying} == {"user"}
    assistant = [i for i in input_items(transport) if ASSISTANT_TEXT in item_text(i)]
    assert {i.get("role") for i in assistant} == {"assistant"}


def test_earlier_tool_calls_and_results_are_sent_as_function_items() -> None:
    _, transport = respond_with(TOOL_CALLS)

    items = input_items(transport)
    calls = [i for i in items if i.get("type") == "function_call"]
    assert [(i["call_id"], i["name"], i["arguments"]) for i in calls] == [
        ("call-earlier", "get_datetime", "{}")
    ]
    outputs = [i for i in items if i.get("type") == "function_call_output"]
    assert [i["call_id"] for i in outputs] == ["call-earlier"]
    output = outputs[0]["output"]
    assert isinstance(output, str)
    assert json.loads(output) == json.loads(EARLIER_RESULT.model_dump_json())


# --- reply ----------------------------------------------------------------------------


def test_function_calls_become_a_tool_call_reply_in_order() -> None:
    reply, _ = respond_with(TOOL_CALLS)

    assert reply == ToolCallReply(
        kind="tool_calls",
        calls=(
            ToolCall(
                call_id="call-1", name="find_place", arguments='{"query": "Synthetic Garden"}'
            ),
            ToolCall(call_id="call-2", name="get_datetime", arguments="{}"),
        ),
    )


def test_unparseable_tool_arguments_are_passed_through_for_python_to_reject() -> None:
    raw = '{"query": '
    payload = response_payload("completed", [function_call("fc_1", "call-1", "find_place", raw)])

    reply, _ = respond_with(payload)

    assert isinstance(reply, ToolCallReply)
    assert reply.calls[0].arguments == raw


def test_message_text_becomes_a_text_reply() -> None:
    reply, _ = respond_with(response_payload("completed", [message("Synthetic final text.")]))

    assert reply == TextReply(kind="text", text="Synthetic final text.")


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(response_payload("incomplete", [message("cut off")]), id="incomplete"),
        pytest.param(response_payload("failed", []), id="failed"),
        pytest.param(response_payload("completed", []), id="no-output"),
        pytest.param(
            response_payload(
                "completed",
                [{"type": "function_call", "id": "fc_1", "call_id": "c", "name": "find_place"}],
            ),
            id="call-without-arguments",
        ),
    ],
)
def test_unusable_responses_are_provider_errors(payload: Doc) -> None:
    transport = mock(ok(payload))

    with pytest.raises(ProviderError):
        model(transport.client, 1).respond(history(), TOOLS)


def test_a_refusal_only_reply_is_a_provider_error_naming_the_refusal() -> None:
    refusal: Doc = {
        "type": "message",
        "id": "msg_refusal",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": "Synthetic refusal."}],
    }
    transport = mock(ok(response_payload("completed", [refusal])))

    with pytest.raises(ProviderError) as raised:
        model(transport.client, 1).respond(history(), TOOLS)

    assert "refusal" in str(raised.value).lower()


# --- failures -------------------------------------------------------------------------


def error_reply(status: int) -> Handler:
    return lambda request: httpx2.Response(
        status, json={"error": {"message": "synthetic failure", "type": "x"}}, headers=FAST_RETRY
    )


def timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("synthetic read timeout", request=request)


def chain_text(error: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = error
    while current is not None:
        parts.append(f"{type(current).__name__} {current}")
        current = current.__cause__ or current.__context__
    return " ".join(parts)


@pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
def test_retryable_statuses_use_the_sdk_retries_then_name_provider_type_and_status(
    status: int, caplog: pytest.LogCaptureFixture
) -> None:
    """O13: the SDK retries 408/409/429/5xx; ``retry-after-ms: 1`` keeps the wait short."""
    caplog.set_level(logging.DEBUG)
    transport = mock(error_reply(status))

    with pytest.raises(ProviderError) as raised:
        model(transport.client, 1).respond(history(), TOOLS)

    assert len(transport.requests) == 2
    message = str(raised.value)
    assert "openai" in message
    assert str(status) in message
    assert "Error" in message  # the SDK error type, e.g. RateLimitError
    assert "synthetic failure" not in message  # never the response body
    assert KEY not in chain_text(raised.value)
    assert KEY not in caplog.text


def test_a_timeout_is_retried_then_a_provider_error(caplog: pytest.LogCaptureFixture) -> None:
    """No response means no retry-after header, so the SDK's own backoff (about 0.5 s) runs."""
    caplog.set_level(logging.DEBUG)
    transport = mock(timeout)

    with pytest.raises(ProviderError) as raised:
        model(transport.client, 1).respond(history(), TOOLS)

    assert len(transport.requests) == 2
    assert "openai" in str(raised.value)
    assert "Timeout" in str(raised.value)
    assert KEY not in chain_text(raised.value)
    assert KEY not in caplog.text


def test_max_retries_zero_makes_a_single_attempt() -> None:
    transport = mock(error_reply(503))

    with pytest.raises(ProviderError):
        model(transport.client, 0).respond(history(), TOOLS)

    assert len(transport.requests) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_provider_errors_without_retry(status: int) -> None:
    transport = mock(error_reply(status))

    with pytest.raises(ProviderError) as raised:
        model(transport.client, 2).respond(history(), TOOLS)

    assert len(transport.requests) == 1
    assert str(status) in str(raised.value)
    assert KEY not in chain_text(raised.value)


def test_malformed_json_is_a_provider_error() -> None:
    transport = mock(
        lambda request: httpx2.Response(
            200, content=b"{not json", headers={"content-type": "application/json"}
        )
    )

    with pytest.raises(ProviderError):
        model(transport.client, 1).respond(history(), TOOLS)
