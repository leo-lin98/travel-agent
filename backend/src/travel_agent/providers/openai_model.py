"""OpenAI Responses API ``AgentModel`` connector (ledger O10, O12, O13).

Uses the OpenAI SDK over the injected httpx2 client; the SDK owns retries. Every request sets
``store: false`` and the model id exactly as given. The reply is read through the SDK's typed
response objects; tool arguments stay the raw string for Python to parse.
"""

from typing import Final

import httpx2
import openai
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseFunctionToolCall,
    ResponseInputItemParam,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
)

from travel_agent.agent import (
    AssistantTextMessage,
    ConversationMessage,
    DeviceLocationMessage,
    InstructionsMessage,
    LoopNoticeMessage,
    ModelMessage,
    ModelReply,
    ProviderError,
    RequestMessage,
    TextReply,
    ToolCall,
    ToolCallReply,
    ToolCallsMessage,
    ToolResultMessage,
    ToolSpec,
)
from travel_agent.providers.retry import payload_error

_BASE_URL: Final = "https://api.openai.com/v1"
_PROVIDER: Final = "openai"


class OpenAIResponsesModel:
    """``AgentModel`` over ``POST /v1/responses``; stateless, with ``store: false``."""

    def __init__(
        self,
        *,
        client: httpx2.Client,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
    ) -> None:
        self._model = model
        self._openai = openai.OpenAI(
            api_key=api_key,
            base_url=_BASE_URL,  # explicit, so OPENAI_BASE_URL cannot redirect the key
            http_client=client,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    def respond(
        self, messages: tuple[ModelMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ModelReply:
        """Send the whole history and return the model's tool calls or final text."""
        try:
            response = self._openai.responses.create(
                model=self._model,
                store=False,
                tools=[_tool(spec) for spec in tools],
                input=[item for message in messages for item in _input_items(message)],
            )
        except openai.APIStatusError as error:
            raise ProviderError(
                f"{_PROVIDER} request failed: {type(error).__name__} HTTP {error.status_code}"
            ) from None
        except openai.OpenAIError as error:
            raise ProviderError(f"{_PROVIDER} request failed: {type(error).__name__}") from None
        except ValueError as error:  # malformed JSON body
            raise ProviderError(
                f"{_PROVIDER} returned an unusable payload ({type(error).__name__})"
            ) from None
        if not _is_response(response):
            raise ProviderError(f"{_PROVIDER} returned an unusable payload (not a response)")
        try:
            return _reply(response)
        except ValueError as error:  # reply exceeds the agent's ToolCall/TextReply limits
            raise payload_error(_PROVIDER, error) from None


def _tool(spec: ToolSpec) -> FunctionToolParam:
    return {
        "type": "function",
        "name": spec.name,
        "description": spec.description,
        "parameters": dict[str, object](spec.parameters),
        "strict": False,  # Python validates arguments; schemas need not meet strict mode rules
    }


def _input_items(message: ModelMessage) -> tuple[ResponseInputItemParam, ...]:
    """Map one history message to Responses input items; untrusted text only in user items."""
    match message:
        case InstructionsMessage(text=text):
            return ({"role": "developer", "content": text},)
        case LoopNoticeMessage():
            return ({"role": "developer", "content": message.model_dump_json()},)
        case ConversationMessage(message=chat):
            return ({"role": chat.role.value, "content": chat.text},)
        case RequestMessage() | DeviceLocationMessage():  # browser-supplied, untrusted (O12)
            return ({"role": "user", "content": message.model_dump_json()},)
        case ToolCallsMessage(calls=calls):
            return tuple(
                {
                    "type": "function_call",
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": call.arguments,
                }
                for call in calls
            )
        case ToolResultMessage(call_id=call_id, result=result):
            return (
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": result.model_dump_json(),
                },
            )
        case AssistantTextMessage(text=text):
            return ({"role": "assistant", "content": text},)


def _is_response(value: object) -> bool:
    """The SDK builds replies without validation: a non-JSON body comes back as plain text,
    and a missing or null ``output`` stays ``None`` despite its type."""
    return isinstance(value, Response) and isinstance(getattr(value, "output", None), list)


def _reply(response: Response) -> ModelReply:
    if response.status != "completed":
        raise ProviderError(f"{_PROVIDER} response status was {response.status}")
    calls = tuple(
        ToolCall(call_id=item.call_id, name=item.name, arguments=item.arguments)
        for item in _validated(response, ResponseFunctionToolCall, "function_call")
    )
    if calls:
        return ToolCallReply(kind="tool_calls", calls=calls)
    parts = tuple(
        part
        for item in _validated(response, ResponseOutputMessage, "message")
        for part in item.content
    )
    text = "".join(p.text for p in parts if isinstance(p, ResponseOutputText))
    if not text and any(isinstance(p, ResponseOutputRefusal) for p in parts):
        raise ProviderError(f"{_PROVIDER} model returned a refusal instead of text")
    if not text:
        raise ProviderError(f"{_PROVIDER} response had neither tool calls nor text")
    return TextReply(kind="text", text=text)


def _validated[T: ResponseFunctionToolCall | ResponseOutputMessage](
    response: Response, shape: type[T], kind: str
) -> tuple[T, ...]:
    """Re-validate the output items of ``kind``: the SDK builds responses without validation,
    so a missing field would otherwise surface as ``None`` (raises ``ValidationError``)."""
    return tuple(
        shape.model_validate(item.model_dump(by_alias=True, warnings=False))
        for item in response.output
        if isinstance(item, shape) and item.type == kind
    )
