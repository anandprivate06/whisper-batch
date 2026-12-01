# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-01

### Added

- `whisper-batch <input> -o <out>`: recursive discovery of audio and video files.
- ffmpeg audio extraction to mono 16 kHz PCM, optional EBU R128 loudness normalisation, and a
  clear error with install hints when ffmpeg is missing.
- Chunking of long files at the quietest point near each boundary.
- Resumable runs: a manifest with per-file status, SHA-256, options fingerprint and attempts;
  a transcript cache so new output formats re-render without re-transcribing.
- Parallel workers and retries with exponential backoff for transient backend errors.
- Backends: `faster-whisper` (optional extra), OpenAI-compatible HTTP API (standard library,
  key from env), and `fake` for tests. Custom backends via `register_backend`.
- Outputs: TXT, SRT, VTT, JSON (segments and word timestamps), with subtitle wrapping
  (`--max-chars`, `--max-lines`).
- Speaker-label hook, plus an experimental loudness-based placeholder (`--diarize energy`).
- Progress bar, text and JSON summaries, and `--dry-run`.
