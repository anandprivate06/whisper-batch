from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from whisper_batch.types import Segment, Transcript, Word
from whisper_batch.writers import (
    WrapOptions,
    build_cues,
    render,
    to_json,
    to_srt,
    to_txt,
    to_vtt,
    write_atomic,
)

NOWRAP = WrapOptions(max_chars=None)


def tr(*segs: Segment) -> Transcript:
    return Transcript(segments=list(segs), language="en", duration=10.0)


def test_srt_basic_and_timestamp_format() -> None:
    t = tr(Segment(0.0, 1.5, "Hello world."), Segment(3661.2345, 3662.0, " Second "))
    assert to_srt(t, NOWRAP) == (
        "1\n00:00:00,000 --> 00:00:01,500\nHello world.\n\n"
        "2\n01:01:01,234 --> 01:01:02,000\nSecond\n"
    )


def test_vtt_basic_escaping_and_speaker() -> None:
    t = tr(Segment(0.0, 1.0, "a < b & c", speaker="SPEAKER_1"))
    assert (
        to_vtt(t, NOWRAP)
        == "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v SPEAKER_1>a &lt; b &amp; c\n"
    )


def test_srt_speaker_prefix() -> None:
    t = tr(Segment(0.0, 1.0, "hi", speaker="SPEAKER_2"))
    assert "[SPEAKER_2] hi" in to_srt(t, NOWRAP)


def test_txt_and_empty_segments() -> None:
    t = tr(Segment(0, 1, "one"), Segment(1, 2, "   "), Segment(2, 3, "two", speaker="S"))
    assert to_txt(t) == "one\nS: two\n"
    assert to_txt(tr()) == ""
    assert to_srt(tr(), NOWRAP) == ""


def test_json_contains_segments_words_and_meta() -> None:
    t = tr(Segment(0.0, 1.0, "hi there", [Word(0.0, 0.4, " hi", 0.9), Word(0.4, 1.0, " there")]))
    data = json.loads(to_json(t, {"source": "a.wav"}))
    assert data["source"] == "a.wav"
    assert data["text"] == "hi there"
    assert data["segments"][0]["words"][0] == {
        "start": 0.0,
        "end": 0.4,
        "word": " hi",
        "probability": 0.9,
    }
    assert Transcript.from_dict(data).segments[0].words[1].word == " there"


def test_wrap_lines_and_cue_split_proportional() -> None:
    text = "the quick brown fox jumps over the lazy dog again and again"
    cues = build_cues([Segment(0.0, 12.0, text)], WrapOptions(max_chars=16, max_lines=2))
    for c in cues:
        assert 1 <= len(c.lines) <= 2
        assert all(len(line) <= 16 for line in c.lines)
    assert " ".join(" ".join(c.lines) for c in cues) == text
    assert cues[0].start == 0.0
    assert cues[-1].end == pytest.approx(12.0)
    assert all(a.end <= b.start + 1e-9 for a, b in itertools.pairwise(cues))


def test_wrap_uses_word_timestamps() -> None:
    words = [Word(0.0, 1.0, " aaaa"), Word(1.0, 2.0, " bbbb"), Word(5.0, 6.0, " cccc")]
    cues = build_cues([Segment(0.0, 6.0, "aaaa bbbb cccc", words)], WrapOptions(10, 1))
    assert [(c.lines, c.start, c.end) for c in cues] == [
        (("aaaa bbbb",), 0.0, 2.0),
        (("cccc",), 5.0, 6.0),
    ]


def test_long_word_gets_its_own_line() -> None:
    cues = build_cues([Segment(0, 2, "a supercalifragilistic b")], WrapOptions(5, 3))
    assert cues[0].lines == ("a", "supercalifragilistic", "b")


def test_overlapping_segments_are_clamped() -> None:
    cues = build_cues([Segment(0, 3, "one"), Segment(2, 4, "two")], NOWRAP)
    assert cues[0].end == 2 and cues[1].start == 2


def test_wrap_options_validation() -> None:
    with pytest.raises(ValueError):
        WrapOptions(max_chars=0)
    with pytest.raises(ValueError):
        WrapOptions(max_lines=0)


def test_render_dispatch_and_unknown() -> None:
    t = tr(Segment(0, 1, "x"))
    assert render("txt", t, NOWRAP) == "x\n"
    assert render("json", t, NOWRAP).startswith("{")
    with pytest.raises(ValueError):
        render("docx", t, NOWRAP)


def test_write_atomic(tmp_path: Path) -> None:
    p = tmp_path / "a" / "b.txt"
    write_atomic(p, "hello")
    assert p.read_text() == "hello"
    assert not any(x.name.endswith(".tmp") for x in p.parent.iterdir())


def test_segment_shift() -> None:
    s = Segment(1.0, 2.0, "x", [Word(1.0, 1.5, "x")]).shifted(10.0)
    assert (s.start, s.end, s.words[0].start) == (11.0, 12.0, 11.0)
