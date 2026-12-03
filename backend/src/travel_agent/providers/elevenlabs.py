"""ElevenLabs speech-to-text connector (ledger O9, decision U4)."""

from typing import Final

import httpx

from travel_agent.agent import ProviderError
from travel_agent.api import TranscriptionError
from travel_agent.providers.retry import Payload, RetryPolicy, fetch_json

_URL: Final = "https://api.elevenlabs.io/v1/speech-to-text"
_PROVIDER: Final = "elevenlabs"


class _Response(Payload):
    text: str


class ElevenLabsTranscriber:
    """``api.Transcriber`` over the ElevenLabs Scribe model."""

    def __init__(
        self, *, client: httpx.Client, api_key: str, retry: RetryPolicy, model_id: str
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._retry = retry
        self._model_id = model_id

    def transcribe(self, audio: bytes, content_type: str) -> str:
        """Return the transcript as given, or raise ``TranscriptionError``."""
        request = self._client.build_request(
            "POST",
            _URL,
            headers={"xi-api-key": self._api_key},
            data={"model_id": self._model_id},
            files={"file": ("audio", audio, content_type)},
            timeout=self._retry.timeout_seconds,
        )
        try:
            return fetch_json(self._client, request, self._retry, _PROVIDER, _Response).text
        except ProviderError as error:
            raise TranscriptionError(str(error)) from error
