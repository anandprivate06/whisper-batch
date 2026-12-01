from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from whisper_batch.backends import (
    BackendError,
    BackendUnavailableError,
    FakeBackend,
    TranscribeOptions,
    available_backends,
    get_backend,
    register_backend,
)
from whisper_batch.backends.faster_whisper import FasterWhisperBackend
from whisper_batch.backends.openai_api import OpenAIBackend, parse_response
from whisper_batch.pipeline import with_retries

from .conftest import make_wav

# ------------------------------------------------------------------ fake


def test_fake_backend_segments(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "a.wav", [(5.0, 0.3)])
    t = FakeBackend(segment_seconds=2).transcribe(wav, TranscribeOptions(word_timestamps=True))
    assert [(s.start, s.end) for s in t.segments] == [(0.0, 2.0), (2.0, 4.0), (4.0, 5.0)]
    assert t.segments[0].words[0].word == " fake"
    assert t.duration == pytest.approx(5.0)
    assert FakeBackend().transcribe(wav, TranscribeOptions()).segments[0].words == []


def test_fake_backend_failures(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "a.wav", [(1.0, 0.3)])
    b = FakeBackend(fail_times=2)
    for _ in range(2):
        with pytest.raises(BackendError):
            b.transcribe(wav, TranscribeOptions())
    assert b.transcribe(wav, TranscribeOptions()).segments


def test_with_retries() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise BackendError("boom", transient=True)
        return "ok"

    assert with_retries(flaky, retries=2, backoff=0.5, sleep=sleeps.append) == "ok"
    assert sleeps == [0.5, 1.0]

    def fatal() -> str:
        raise BackendError("bad request", transient=False)

    with pytest.raises(BackendError):
        with_retries(fatal, retries=5, backoff=0, sleep=sleeps.append)
    assert len(sleeps) == 2  # no retry on non-transient errors

    calls["n"] = -10
    with pytest.raises(BackendError):
        with_retries(flaky, retries=1, backoff=0, sleep=lambda _s: None)


def test_registry() -> None:
    assert {"fake", "faster-whisper", "openai"} <= set(available_backends())
    with pytest.raises(BackendUnavailableError, match="unknown backend"):
        get_backend("nope")
    register_backend("fake2", lambda **kw: FakeBackend(text="custom", **kw))
    assert get_backend("fake2").fingerprint().endswith("custom")


# ------------------------------------------------------------------ faster-whisper


class _FakeModel:
    def __init__(self, name: str, **kw: Any) -> None:
        self.name = name
        self.kw = kw
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, path: str, **kw: Any) -> tuple[Any, Any]:
        self.calls.append(kw)
        w = SimpleNamespace(start=0.0, end=0.5, word=" hi", probability=0.8)
        seg = SimpleNamespace(start=0.0, end=1.0, text=" hi there ", words=[w])
        return iter([seg]), SimpleNamespace(language="en", duration=1.0)


def test_faster_whisper_with_injected_model(tmp_path: Path) -> None:
    created: list[_FakeModel] = []

    def factory(name: str, **kw: Any) -> _FakeModel:
        m = _FakeModel(name, **kw)
        created.append(m)
        return m

    b = FasterWhisperBackend(model="tiny", device="cpu", model_factory=factory)
    wav = make_wav(tmp_path / "a.wav", [(1.0, 0.3)])
    t = b.transcribe(wav, TranscribeOptions(language="hi", word_timestamps=True, prompt="BGMI"))
    b.transcribe(wav, TranscribeOptions())
    assert len(created) == 1  # model loaded once
    assert created[0].name == "tiny" and created[0].kw["device"] == "cpu"
    assert created[0].calls[0]["language"] == "hi"
    assert created[0].calls[0]["word_timestamps"] is True
    assert created[0].calls[0]["initial_prompt"] == "BGMI"
    assert t.segments[0].text == "hi there"
    assert t.segments[0].words[0].probability == 0.8
    assert t.language == "en"
    assert "tiny" in b.fingerprint()


def test_faster_whisper_missing_dependency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    b = FasterWhisperBackend()
    with pytest.raises(BackendUnavailableError, match="pip install"):
        b.transcribe(make_wav(tmp_path / "a.wav", [(0.5, 0.1)]), TranscribeOptions())


def test_faster_whisper_runtime_error_is_not_transient(tmp_path: Path) -> None:
    class Broken(_FakeModel):
        def transcribe(self, path: str, **kw: Any) -> tuple[Any, Any]:
            raise RuntimeError("CUDA out of memory")

    b = FasterWhisperBackend(model_factory=Broken)
    with pytest.raises(BackendError) as ei:
        b.transcribe(make_wav(tmp_path / "a.wav", [(0.5, 0.1)]), TranscribeOptions())
    assert not ei.value.transient


# ------------------------------------------------------------------ OpenAI-compatible


class _Recorder:
    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.requests: list[tuple[str, bytes, dict[str, str], float]] = []

    def __call__(
        self, url: str, body: bytes, headers: dict[str, str], timeout: float
    ) -> tuple[int, bytes]:
        self.requests.append((url, body, headers, timeout))
        return self.status, self.body


VERBOSE = {
    "language": "english",
    "duration": 3.0,
    "text": "hello world again",
    "segments": [
        {"id": 0, "start": 0.0, "end": 1.5, "text": " hello world"},
        {"id": 1, "start": 1.5, "end": 3.0, "text": " again"},
    ],
    "words": [
        {"word": "hello", "start": 0.0, "end": 0.6},
        {"word": "world", "start": 0.7, "end": 1.4},
        {"word": "again", "start": 1.6, "end": 2.9},
    ],
}


@pytest.fixture
def api_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("TEST_STT_KEY", "sk-test-not-real")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    return "sk-test-not-real"


def test_openai_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_KEY_ENV", raising=False)
    with pytest.raises(BackendUnavailableError, match="MISSING_KEY_ENV"):
        OpenAIBackend(api_key_env="MISSING_KEY_ENV")


def test_openai_request_and_parse(api_key: str, tmp_path: Path) -> None:
    rec = _Recorder(200, VERBOSE)
    b = OpenAIBackend(
        api_key_env="TEST_STT_KEY", base_url="https://stt.example.test/v1/", http_post=rec
    )
    wav = make_wav(tmp_path / "a.wav", [(1.0, 0.3)])
    t = b.transcribe(wav, TranscribeOptions(language="en", word_timestamps=True, prompt="hi"))
    url, body, headers, _ = rec.requests[0]
    assert url == "https://stt.example.test/v1/audio/transcriptions"
    assert headers["Authorization"] == f"Bearer {api_key}"
    assert headers["Content-Type"].startswith("multipart/form-data; boundary=")
    for needle in (
        b'name="model"\r\n\r\nwhisper-1',
        b'name="language"\r\n\r\nen',
        b'name="response_format"\r\n\r\nverbose_json',
        b"\r\n\r\nword\r\n",
        b'name="prompt"\r\n\r\nhi',
        b'filename="a.wav"',
    ):
        assert needle in body
    assert [s.text for s in t.segments] == ["hello world", "again"]
    assert [w.word for w in t.segments[0].words] == [" hello", " world"]
    assert t.duration == 3.0
    assert api_key not in repr(b)


def test_openai_without_word_timestamps(api_key: str, tmp_path: Path) -> None:
    rec = _Recorder(200, VERBOSE)
    b = OpenAIBackend(api_key_env="TEST_STT_KEY", http_post=rec)
    b.transcribe(make_wav(tmp_path / "a.wav", [(1.0, 0.3)]), TranscribeOptions())
    assert b"\r\n\r\nword\r\n" not in rec.requests[0][1]
    assert rec.requests[0][0] == "https://api.openai.com/v1/audio/transcriptions"


@pytest.mark.parametrize(
    ("status", "transient"), [(429, True), (500, True), (503, True), (400, False), (401, False)]
)
def test_openai_http_errors(api_key: str, tmp_path: Path, status: int, transient: bool) -> None:
    rec = _Recorder(status, {"error": {"message": "nope"}})
    b = OpenAIBackend(api_key_env="TEST_STT_KEY", http_post=rec)
    with pytest.raises(BackendError) as ei:
        b.transcribe(make_wav(tmp_path / "a.wav", [(0.2, 0.3)]), TranscribeOptions())
    assert ei.value.transient is transient
    assert api_key not in str(ei.value)
    if not transient:
        assert "nope" in str(ei.value)


def test_openai_invalid_json(api_key: str, tmp_path: Path) -> None:
    b = OpenAIBackend(api_key_env="TEST_STT_KEY", http_post=_Recorder(200, b"<html>"))
    with pytest.raises(BackendError):
        b.transcribe(make_wav(tmp_path / "a.wav", [(0.2, 0.3)]), TranscribeOptions())


def test_openai_rejects_oversized_chunk(
    api_key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import whisper_batch.backends.openai_api as mod

    monkeypatch.setattr(mod, "MAX_UPLOAD_BYTES", 1000)
    b = OpenAIBackend(api_key_env="TEST_STT_KEY", http_post=_Recorder(200, VERBOSE))
    with pytest.raises(BackendError, match="chunk-seconds") as ei:
        b.transcribe(make_wav(tmp_path / "a.wav", [(1.0, 0.3)]), TranscribeOptions())
    assert not ei.value.transient


def test_openai_base_url_validation(api_key: str) -> None:
    with pytest.raises(BackendUnavailableError):
        OpenAIBackend(api_key_env="TEST_STT_KEY", base_url="file:///etc/passwd")


def test_parse_text_only_response() -> None:
    t = parse_response({"text": "just text"}, fallback_duration=4.0)
    assert len(t.segments) == 1
    assert (t.segments[0].start, t.segments[0].end, t.segments[0].text) == (0.0, 4.0, "just text")
    assert parse_response({"text": ""}).segments == []
