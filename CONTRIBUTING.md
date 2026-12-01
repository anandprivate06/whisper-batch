# Contributing to whisper-batch

Thanks for helping. Small, focused pull requests are easiest to review.

## Setup

```bash
uv sync
uv run pytest                     # needs ffmpeg for the end-to-end tests; they skip without it
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Tests never touch the network or need API keys. They use the `fake` backend, tiny audio
generated with ffmpeg (or Python's `wave` module), a fake model object for faster-whisper, and
a fake HTTP function for the OpenAI-compatible backend.

## Ground rules

- Don't commit real recordings or transcripts of real people. Generate test audio.
- Keep the core free of runtime dependencies; heavy engines go behind optional extras.
- New backends must be thread-safe (or serialise internally), read keys from env vars only,
  and mark which errors are `transient` (retried) and which are not.
- Be honest in docs: no unmeasured speed or accuracy claims, no hard-coded prices.

## Code map

| File | What it does |
|---|---|
| `src/whisper_batch/pipeline.py` | `Config`, `Pipeline`, skip and resume logic, retries, summary |
| `src/whisper_batch/manifest.py` | the JSON manifest and content hashing |
| `src/whisper_batch/media.py` | ffmpeg detection, audio extraction, WAV chunking |
| `src/whisper_batch/discovery.py` | recursive media discovery |
| `src/whisper_batch/writers.py` | TXT, SRT, VTT, JSON and cue wrapping |
| `src/whisper_batch/backends/` | `fake`, `faster_whisper`, `openai_api`, registry |
| `src/whisper_batch/diarize.py` | speaker-label hook and the experimental energy placeholder |
| `src/whisper_batch/cli.py` | argument parsing and exit codes |

## Commits and PRs

- Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- CI must pass: lint, format, mypy (strict), tests on Python 3.10–3.13, with and without ffmpeg.
- By contributing you agree your work is licensed under Apache-2.0.

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).
