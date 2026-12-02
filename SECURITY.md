# Security policy

## Supported versions

Only the latest released version receives fixes while the project is in 0.x.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's private
vulnerability reporting ("Report a vulnerability" on the repository's Security tab).
Contact address: hello@vexlari.tech.

Include a description, steps to reproduce (with generated or public-domain media), and the
impact. We aim to acknowledge reports within 7 days.

Examples of security-relevant issues:

- API keys leaking into logs, error messages, the manifest or output files;
- path handling that writes outside the output directory;
- unsafe handling of untrusted media passed to ffmpeg (we always pass arguments as a list,
  never through a shell);
- temporary audio files left readable after a run.

## Data handling

With the `faster-whisper` backend, audio stays local. With the `openai` backend, audio chunks
are uploaded to the configured server. Keys are read from environment variables only. There is
no telemetry.
