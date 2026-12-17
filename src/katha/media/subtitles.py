"""Build an .srt file from the shots. Shot timing is known exactly (each clip lasts as long as its
shot), so no speech recognition is needed. Long narration is split into short cues, timed in
proportion to their length. Upload the .srt to YouTube as captions rather than burning it in:
viewers can switch it off and YouTube indexes it for search."""

from __future__ import annotations

import re
from pathlib import Path

MAX_CUE_CHARS = 60


def _split_cues(text: str) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[।.!?])\s+", text.strip()) if s.strip()]
    cues: list[str] = []
    for sentence in sentences:
        words, line = sentence.split(), ""
        for word in words:
            if line and len(line) + 1 + len(word) > MAX_CUE_CHARS:
                cues.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        if line:
            cues.append(line)
    return cues


def _timestamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(segments: list[tuple[str, float, float]]) -> str:
    """`segments` are (text, start, end) in seconds, one per shot."""
    blocks: list[str] = []
    for text, start, end in segments:
        cues = _split_cues(text)
        total_chars = sum(len(c) for c in cues) or 1
        cursor = start
        for cue in cues:
            cue_end = cursor + (end - start) * len(cue) / total_chars
            blocks.append(f"{len(blocks) + 1}\n{_timestamp(cursor)} --> {_timestamp(cue_end)}\n{cue}\n")
            cursor = cue_end
    return "\n".join(blocks)


def write_srt(segments: list[tuple[str, float, float]], path: Path) -> None:
    path.write_text(build_srt(segments), encoding="utf-8")
