"""Pick working model names. Gemini model names change every few months, so a hard-coded default
eventually breaks. If a configured model is not offered to this API key, the newest stable model
of the same family is used instead, and the choice is logged."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Family:
    role: str
    pattern: re.Pattern[str]


FAMILIES = {
    "text": Family("text", re.compile(r"^gemini-(\d+(?:\.\d+)?)-flash$")),
    "image": Family("image", re.compile(r"^gemini-(\d+(?:\.\d+)?)-flash-image(?:-preview)?$")),
    "tts": Family("tts", re.compile(r"^gemini-(\d+(?:\.\d+)?)-flash(?:-preview)?-tts(?:-preview)?$")),
    "video": Family("video", re.compile(r"^veo-(\d+(?:\.\d+)?)-fast-generate(?:-preview)?(?:-\d+)?$")),
}


def _version(match: re.Match[str]) -> tuple[int, ...]:
    return tuple(int(p) for p in match.group(1).split("."))


def resolve(role: str, configured: str, available: Iterable[str]) -> str:
    names = {n.removeprefix("models/") for n in available}
    if not names or configured in names:
        return configured
    family = FAMILIES[role]
    candidates = [(m, n) for n in names if (m := family.pattern.match(n))]
    if not candidates:
        log.warning("No %s model found for this key; keeping '%s'", role, configured)
        return configured
    # Prefer non-preview builds at the same version.
    best = max(candidates, key=lambda mn: (_version(mn[0]), "preview" not in mn[1]))[1]
    log.warning("Model '%s' is not available; using '%s' for %s", configured, best, role)
    return best
