from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Protocol

from katha.ai.gemini import GeminiClient
from katha.config import Settings, get_settings
from katha.models import Project
from katha.store import ProjectStore

log = logging.getLogger("katha")


class ImageProvider(Protocol):
    def generate_image(
        self, prompt: str, *, references: list[tuple[str, Path]] | None = None, aspect_ratio: str = "16:9"
    ) -> bytes: ...


class SpeechProvider(Protocol):
    def synthesize_speech(
        self, text: str, *, voice_name: str, style: str, language: str, speed: float = 1.0
    ) -> bytes: ...


@dataclass
class Context:
    """Everything a stage needs. Stages mutate `project` and call `save()` after each costly
    artifact, so an interrupted run resumes where it stopped.

    `ai` is Gemini, used for text (planning, metadata). `images` and `speech` follow the
    project's provider choice, so a project can be fully free (local + kokoro)."""

    project: Project
    store: ProjectStore = field(default_factory=ProjectStore)
    settings: Settings = field(default_factory=get_settings)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def ledger(self) -> Path:
        return self.dir / "usage.jsonl"

    @cached_property
    def ai(self) -> GeminiClient:
        return GeminiClient(self.settings, ledger=self.ledger)

    @cached_property
    def images(self) -> ImageProvider:
        if self.project.image_provider == "photos":
            return NoDrawing()
        if self.project.image_provider == "local":
            from katha.ai.local import LocalImages

            return LocalImages(self.settings, ledger=self.ledger)
        return self.ai

    @cached_property
    def speech(self) -> SpeechProvider:
        if self.project.voice_provider == "kokoro":
            from katha.ai.local import KokoroSpeech

            return KokoroSpeech(self.settings, ledger=self.ledger)
        return self.ai

    @property
    def photos_only(self) -> bool:
        return self.project.image_provider == "photos"

    @property
    def dir(self) -> Path:
        return self.store.dir(self.project.slug)

    def path(self, relative: str) -> Path:
        return self.store.path(self.project, relative)

    def has(self, relative: str | None) -> bool:
        return self.store.has(self.project, relative)

    def save(self) -> None:
        with self.lock:  # stages may render scenes in parallel threads
            self.store.save(self.project)


class NoDrawing:
    """Image provider of a photos-only project: drawing anything is a bug, so say so clearly."""

    def generate_image(self, prompt: str, *, references=None, aspect_ratio: str = "16:9") -> bytes:
        raise RuntimeError(
            "This project uses real photos only (--images photos). Run `katha media <slug>` so every "
            "picture has a photo."
        )
