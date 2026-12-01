"""OpenAI-compatible ``/audio/transcriptions`` backend (standard library only).

Works with any server that implements the same multipart API. The API key is
read from an environment variable (``OPENAI_API_KEY`` by default) and is never
logged. Audio is uploaded to the configured server: see "Data handling" in the
README.
"""

from __future__ import annotations

import json
import os
import secrets
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..types import Segment, Transcript, Word
from .base import BackendError, BackendUnavailableError, TranscribeOptions

# (url, body, headers, timeout) -> (status, response bytes)
HttpPost = Callable[[str, bytes, dict[str, str], float], tuple[int, bytes]]

DEFAULT_BASE_URL = "https://api.openai.com/v1"
# Uploads above this are rejected by OpenAI's hosted API at the time of writing; other
# servers may differ. Keep --chunk-seconds low enough (16 kHz mono WAV is ~1.9 MB/min).
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _urllib_post(
    url: str, body: bytes, headers: dict[str, str], timeout: float
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise BackendError(f"network error: {exc}", transient=True) from exc


def _multipart(
    fields: list[tuple[str, str]], file_field: str, file_path: Path
) -> tuple[bytes, str]:
    boundary = "wb-" + secrets.token_hex(16)
    parts: list[bytes] = []
    for name, value in fields:
        header = f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
        parts.append(f"{header}{value}\r\n".encode())
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
            f'filename="{file_path.name}"\r\nContent-Type: audio/wav\r\n\r\n'
        ).encode()
    )
    parts.append(file_path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class OpenAIBackend:
    name = "openai"

    def __init__(
        self,
        *,
        model: str = "whisper-1",
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 600.0,
        response_format: str = "verbose_json",
        http_post: HttpPost | None = None,
    ) -> None:
        key = os.environ.get(api_key_env)
        if not key:
            raise BackendUnavailableError(
                f"the openai backend needs an API key in the {api_key_env} environment variable"
            )
        self._api_key = key
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip(
            "/"
        )
        if not self.base_url.startswith(("https://", "http://")):
            raise BackendUnavailableError(f"invalid base URL: {self.base_url!r}")
        self.timeout = timeout
        self.response_format = response_format
        self._post = http_post or _urllib_post

    def fingerprint(self) -> str:
        return f"openai:{self.base_url}:{self.model}:{self.response_format}"

    def __repr__(self) -> str:  # never show the key
        return f"OpenAIBackend(model={self.model!r}, base_url={self.base_url!r})"

    def transcribe(self, audio: Path, options: TranscribeOptions) -> Transcript:
        size = audio.stat().st_size
        if size > MAX_UPLOAD_BYTES:
            raise BackendError(
                f"chunk is {size / 1e6:.1f} MB, above the {MAX_UPLOAD_BYTES / 1e6:.0f} MB upload "
                "limit; lower --chunk-seconds",
                transient=False,
            )
        fields = [("model", self.model), ("response_format", self.response_format)]
        if options.language:
            fields.append(("language", options.language))
        if options.prompt:
            fields.append(("prompt", options.prompt))
        if self.response_format == "verbose_json":
            fields.append(("timestamp_granularities[]", "segment"))
            if options.word_timestamps:
                fields.append(("timestamp_granularities[]", "word"))
        body, content_type = _multipart(fields, "file", audio)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": content_type,
            "Accept": "application/json",
        }
        status, payload = self._post(
            f"{self.base_url}/audio/transcriptions", body, headers, self.timeout
        )
        if status == 429 or status >= 500:
            raise BackendError(f"HTTP {status} from transcription API", transient=True)
        if status >= 400:
            raise BackendError(
                f"HTTP {status} from transcription API: {_error_message(payload)}", transient=False
            )
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise BackendError("transcription API returned invalid JSON", transient=True) from exc
        return parse_response(data, fallback_duration=_wav_seconds(size))


def _wav_seconds(size: int) -> float:
    return max(0.0, (size - 44) / (2 * 16_000))


def _error_message(payload: bytes) -> str:
    try:
        data = json.loads(payload)
        msg = data.get("error", {}).get("message") if isinstance(data, dict) else None
        return str(msg)[:300] if msg else payload[:300].decode("utf-8", "replace")
    except (json.JSONDecodeError, AttributeError):
        return payload[:300].decode("utf-8", "replace")


def parse_response(data: dict[str, Any], *, fallback_duration: float = 0.0) -> Transcript:
    """Convert a ``verbose_json`` (or plain ``json``) response into a Transcript."""
    duration = float(data.get("duration") or fallback_duration)
    words_all = [
        Word(float(w["start"]), float(w["end"]), " " + str(w["word"]).strip())
        for w in data.get("words") or []
    ]
    raw_segments = data.get("segments") or []
    segments: list[Segment] = []
    for s in raw_segments:
        start, end = float(s["start"]), float(s["end"])
        words = [w for w in words_all if w.start >= start - 1e-3 and w.end <= end + 1e-3]
        segments.append(Segment(start, end, str(s.get("text", "")).strip(), words))
    if not segments and str(data.get("text", "")).strip():
        segments = [Segment(0.0, duration, str(data["text"]).strip(), words_all)]
    return Transcript(segments=segments, language=data.get("language"), duration=duration)
