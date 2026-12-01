# Good first issues

Each item is scoped to be doable in a few hours. Comment on the matching GitHub issue before
starting so work is not duplicated. Use generated or public-domain audio only.

### 1. `--translate` flag
**Context:** Whisper can translate to English (`task="translate"`).
**Acceptance:** add `translate: bool` to `TranscribeOptions`; pass `task="translate"` in
`backends/faster_whisper.py`; for the OpenAI backend call `/audio/translations`; include it in
the fingerprint; tests with the fake model and the fake HTTP function.
**Pointers:** `backends/base.py`, `backends/faster_whisper.py`, `backends/openai_api.py`, `pipeline.py` (`_fingerprint`).

### 2. Output-folder lock
**Context:** two concurrent runs on one output folder can interleave manifest writes.
**Acceptance:** create `.whisper-batch/lock` (with the PID) at start and remove it at exit;
refuse to start if a live process holds it; `--ignore-lock` to override; tests.
**Pointers:** `pipeline.py` (`Pipeline.run`), `manifest.py`.

### 3. `--max-duration-per-cue`
**Context:** long cues are hard to read even when they fit the line limits.
**Acceptance:** split cues longer than N seconds at word boundaries; tests in `tests/test_writers.py`.
**Pointers:** `writers.py` (`build_cues`).

### 4. Plain-text output with timestamps
**Context:** some users want `[00:01:23] text` lines.
**Acceptance:** new format `tsv` or a `--txt-timestamps` flag; tests.
**Pointers:** `writers.py` (`to_txt`, `FORMATS`).

### 5. `--exclude` glob patterns
**Context:** users want to skip folders like `raw/` or `*_backup.mp4`.
**Acceptance:** repeatable `--exclude GLOB` matched against the relative path; tests.
**Pointers:** `discovery.py`, `cli.py`.

### 6. Report the slowest files
**Context:** the summary does not show where time went.
**Acceptance:** the text summary lists the 5 slowest files with their real-time factor
(audio seconds ÷ wall seconds); JSON already has `elapsed` per file.
**Pointers:** `pipeline.py` (`Summary.format_text`).

### 7. Chunk overlap
**Context:** cuts can split words, and the model gets no context from the previous chunk.
**Acceptance:** `--chunk-overlap SECONDS`; drop segments from the overlap region of the later
chunk whose start falls before the previous chunk's end; tests with the fake backend.
**Pointers:** `media.py` (`split_wav`), `pipeline.py` (`_transcribe`).

### 8. whisper.cpp server backend
**Context:** whisper.cpp ships an HTTP server with an `/inference` endpoint.
**Acceptance:** `backends/whispercpp.py` using only the standard library, with an injectable
HTTP function and mocked tests, registered as `whisper-cpp`.
**Pointers:** `backends/openai_api.py` as a template, `backends/__init__.py`.

### 9. `--list-backends` and `--check`
**Context:** users want to confirm their setup before a long run.
**Acceptance:** `--check` reports ffmpeg path and version, the chosen backend's availability
(import or key present) and exits; tests.
**Pointers:** `cli.py`, `media.find_ffmpeg`.

### 10. Clean up stale cache entries
**Context:** `.whisper-batch/transcripts/` keeps transcripts for files that changed or were removed.
**Acceptance:** `whisper-batch --prune-cache OUT` deletes cache files not referenced by the
manifest; dry-run by default with `--yes` to delete; tests.
**Pointers:** `manifest.py`, `pipeline.py` (`_cache_path`).

### 11. Windows path tests
**Context:** CI runs on Linux only.
**Acceptance:** add `windows-latest` to the CI matrix (ffmpeg via `choco`), fix any path issues.
**Pointers:** `.github/workflows/ci.yml`, `discovery.py`, `pipeline.py` (`output_bases`).

### 12. Per-language subtitle line defaults
**Context:** 42 characters per line suits Latin scripts; CJK subtitles usually use fewer.
**Acceptance:** when `--max-chars` is not given and the language is `zh`, `ja` or `ko`, default
to 16, and split on characters rather than spaces; tests.
**Pointers:** `writers.py`, `cli.py`.
