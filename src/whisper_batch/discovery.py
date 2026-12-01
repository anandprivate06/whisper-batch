"""Recursive discovery of media files."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aif", ".aiff",
     ".amr", ".mka"}
)  # fmt: skip
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpeg", ".mpg", ".ts",
     ".mts", ".3gp"}
)  # fmt: skip
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def normalise_extensions(exts: Iterable[str]) -> frozenset[str]:
    return frozenset("." + e.lower().lstrip(".") for e in exts if e.strip())


def discover(
    root: Path,
    *,
    extensions: frozenset[str] = MEDIA_EXTENSIONS,
    exclude: Iterable[Path] = (),
    include_hidden: bool = False,
) -> list[Path]:
    """Return media files under ``root`` (sorted, relative-path order).

    Hidden files/directories are skipped unless ``include_hidden``. Paths in
    ``exclude`` (for example an output directory inside the input) are pruned.
    Symlinked directories are not followed, which avoids cycles.
    """
    root = root.resolve()
    if root.is_file():
        return [root] if root.suffix.lower() in extensions else []
    excluded = {p.resolve() for p in exclude}
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if (include_hidden or not d.startswith(".")) and (current / d).resolve() not in excluded
        )
        for name in sorted(filenames):
            if not include_hidden and name.startswith("."):
                continue
            p = current / name
            if p.suffix.lower() in extensions and p.is_file():
                found.append(p)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())
