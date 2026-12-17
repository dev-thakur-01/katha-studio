"""Thin wrapper over the Gemini API (google-genai SDK).

Every model call in the project goes through this class, which gives one place for retries,
model names and the usage ledger used for cost tracking.
"""

from __future__ import annotations

import io
import json
import logging
import random
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from katha.ai.model_resolver import resolve
from katha.config import Settings, get_settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

TTS_SAMPLE_RATE = 24_000  # Gemini TTS returns 16-bit mono PCM at 24 kHz
RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


class GenerationError(RuntimeError):
    """The model answered but produced no usable output (e.g. blocked by a safety filter)."""


class GeminiClient:
    def __init__(self, settings: Settings | None = None, ledger: Path | None = None) -> None:
        self.settings = settings or get_settings()
        s = self.settings
        # Paid key first; the free-tier key takes over when the paid one runs out of credit.
        free = [k.strip() for k in s.gemini_free_api_key.split(",")]
        self._keys = [k for k in (s.gemini_api_key, *free) if k]
        if not self._keys:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add it.")
        self._client = self._make_client(self._keys[0])
        self.ledger = ledger
        self._resolved: dict[str, str] = {}
        self._exhausted: set[str] = set()  # text models whose daily quota is used up
        self._overloaded: set[str] = set()  # text models answering 503 (busy) right now
        self._available: list[str] | None = None

    def _make_client(self, key: str) -> genai.Client:
        # v1beta: SDK 3.x defaults to the stable v1 API, which has no speech (TTS) or Veo models.
        # Timeout in ms: without one a stalled connection can hang a run for hours.
        options = types.HttpOptions(
            api_version=self.settings.api_version, timeout=int(self.settings.request_timeout_seconds * 1000)
        )
        return genai.Client(api_key=key, http_options=options)

    def _switch_to_free_key(self) -> bool:
        """Out of prepaid credit: continue on the free-tier key, if one is set."""
        if not self._next_key():
            return False
        log.warning("Gemini credit used up (402); continuing with GEMINI_FREE_API_KEY (free tier)")
        return True

    def _next_key(self) -> bool:
        """Drop the current key and continue on the next one, with every model fresh again."""
        if len(self._keys) < 2:
            return False
        self._keys.pop(0)
        self._client = self._make_client(self._keys[0])
        self._resolved, self._available = {}, None  # another key may offer different models
        self._exhausted.clear()
        self._overloaded.clear()
        return True

    def model(self, role: str) -> str:
        """Configured model for a role ('text', 'image', 'tts', 'video'), swapped for the newest
        available one of its family if this API key cannot use it."""
        if not self._resolved:
            try:
                available = [m.name or "" for m in self._client.models.list()]
                self._available = [a.removeprefix("models/") for a in available]
            except errors.APIError as exc:
                log.warning("Could not list models (%s); using configured names", exc.code)
                available = []
            s = self.settings
            configured = {
                "text": s.text_model,
                "image": s.image_model,
                "tts": s.tts_model,
                "video": s.video_model,
            }
            self._resolved = {r: resolve(r, name, available) for r, name in configured.items()}
        return self._resolved[role]

    def available_models(self) -> list[str]:
        return sorted((m.name or "").removeprefix("models/") for m in self._client.models.list())

    # ------------------------------------------------------------------ text

    def generate_json(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        extra_parts: list[types.Part] | None = None,
        temperature: float = 0.7,
        model: str | None = None,
        low_media_resolution: bool = False,
    ) -> T:
        """Ask for JSON matching `schema` and return it validated. On the free tier, a model whose
        daily quota is used up is swapped for the next fallback model and the call repeated."""
        while True:
            skip = self._exhausted | self._overloaded
            chosen = model if model and model not in skip else self._text_model()
            try:
                return self._generate_json(
                    prompt, schema, system, extra_parts, temperature, chosen, low_media_resolution
                )
            except errors.APIError as exc:
                # Daily free quota used up, or the model still overloaded after the retries.
                if not (_daily_quota_hit(exc) or exc.code == 503):
                    raise
                if exc.code == 503:
                    self._overloaded.add(chosen)  # temporary: tried again after a pause
                    log.warning("%s overloaded; switching model", chosen)
                elif self._next_key():  # another free key has its own daily quota
                    log.warning("%s daily quota used up; switching to the next free key", chosen)
                else:
                    self._exhausted.add(chosen)
                    log.warning("%s daily quota used up; switching model", chosen)

    def _text_model(self) -> str:
        """The configured text model, or the first fallback whose daily quota is not used up."""
        self.model("text")  # make sure the list of available models is loaded
        available = self._available or []
        candidates = [self.model("text"), *self.settings.text_fallback_models]
        usable = [
            n for n in candidates
            if n not in self._exhausted and (n == candidates[0] or not available or n in available)
        ]
        for round_ in range(self.settings.overload_rounds + 1):
            for name in usable:
                if name not in self._overloaded:
                    return name
            if not usable or round_ == self.settings.overload_rounds:
                break
            wait = self.settings.overload_wait_seconds
            log.warning("Every text model is overloaded; waiting %.0f s before trying again", wait)
            time.sleep(wait)
            self._overloaded.clear()
        if not usable:
            raise RuntimeError("Every text model has used up its daily free quota; try again tomorrow.")
        raise RuntimeError("Every text model stayed overloaded; try again later.")

    def _generate_json(
        self,
        prompt: str,
        schema: type[T],
        system: str | None,
        extra_parts: list[types.Part] | None,
        temperature: float,
        model: str,
        low_media_resolution: bool,
    ) -> T:
        contents: list[types.Part | str] = [*(extra_parts or []), prompt]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            thinking_config=self._thinking(model),
            # Low resolution cuts video input tokens ~3x; enough to follow a story.
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW if low_media_resolution else None,
        )
        response = self._retry(
            lambda: self._client.models.generate_content(model=model, contents=contents, config=config)
        )
        self._record("text", model, response.usage_metadata)
        text = response.text or ""
        try:
            return schema.model_validate_json(text)
        except ValueError:
            # Recover from a fenced or prefixed reply before giving up.
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                return schema.model_validate_json(text[start : end + 1])
            raise GenerationError(f"Model did not return valid JSON: {text[:500]}") from None

    def _thinking(self, model: str) -> types.ThinkingConfig | None:
        """Low thinking for Gemini 3+ models: hidden reasoning tokens are billed as output."""
        level = self.settings.text_thinking_level
        if level and model.startswith("gemini-") and not model.startswith(("gemini-2", "gemini-1")):
            return types.ThinkingConfig(thinking_level=level)
        return None

    def video_url_part(self, url: str, fps: float | None = None) -> types.Part:
        """A YouTube URL that Gemini can watch directly, without downloading the video.
        `fps` below 1 samples fewer frames (cheaper); the soundtrack is always heard in full."""
        return types.Part(
            file_data=types.FileData(file_uri=url),
            video_metadata=types.VideoMetadata(fps=fps) if fps else None,
        )

    # ----------------------------------------------------------------- image

    def generate_image(
        self,
        prompt: str,
        *,
        references: list[tuple[str, Path]] | None = None,
        aspect_ratio: str = "16:9",
    ) -> bytes:
        """Generate one image. `references` are (label, path) pairs: each label is placed in the
        prompt right before its image, so the model knows which reference is which character."""
        parts: list[types.Part | str] = []
        for label, path in references or []:
            parts.append(f"Reference image for {label}:")
            parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=_mime(path)))
        parts.append(prompt)
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
        )
        model = self.model("image")
        response = self._retry(
            lambda: self._client.models.generate_content(model=model, contents=parts, config=config)
        )
        self._record("image", model, response.usage_metadata, units=1)
        for part in _parts(response):
            if part.inline_data and part.inline_data.data:
                return part.inline_data.data
        raise GenerationError(f"No image returned ({_finish_reason(response)})")

    # ------------------------------------------------------------------- tts

    def synthesize_speech(
        self, text: str, *, voice_name: str, style: str, language: str, speed: float = 1.0
    ) -> bytes:
        """Return WAV bytes. The same voice_name + style on every call keeps the voice consistent.

        `style` is a short direction such as "Say slowly, in a warm storyteller voice". Some TTS
        models (the 2.5 family) follow a direction placed before the text; newer ones read the
        whole prompt aloud and reject system instructions, so for those (tts_follows_directions
        = false) only the text is sent and the voice name alone sets the sound."""
        prompt = f"{style.rstrip(':. ')}: {text}" if self.settings.tts_follows_directions else text
        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                language_code=language,
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                ),
            ),
        )
        model = self.model("tts")
        response = self._retry(
            lambda: self._client.models.generate_content(model=model, contents=prompt, config=config)
        )
        pcm = b"".join(p.inline_data.data for p in _parts(response) if p.inline_data and p.inline_data.data)
        if not pcm:
            raise GenerationError(f"No audio returned ({_finish_reason(response)})")
        seconds = len(pcm) / (TTS_SAMPLE_RATE * 2)
        self._record("tts", model, response.usage_metadata, units=round(seconds, 2))
        return _pcm_to_wav(pcm)

    # ----------------------------------------------------------------- video

    def generate_video(
        self,
        prompt: str,
        *,
        first_frame: Path,
        duration_seconds: int = 8,
        aspect_ratio: str = "16:9",
        negative_prompt: str | None = None,
        poll_seconds: int = 10,
        timeout_seconds: int = 900,
    ) -> bytes:
        """Animate a keyframe with AI video. Starting from our own keyframe keeps the characters
        on-model. This is the most expensive call in the project; the caller enforces a budget."""
        model = self.model("video")
        image = types.Image(image_bytes=first_frame.read_bytes(), mime_type=_mime(first_frame))
        config = types.GenerateVideosConfig(
            number_of_videos=1,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            negative_prompt=negative_prompt,
            generate_audio=False,  # narration and music are added later, consistently
        )
        operation = self._retry(
            lambda: self._client.models.generate_videos(
                model=model, prompt=prompt, image=image, config=config
            )
        )
        deadline = time.monotonic() + timeout_seconds
        while not operation.done:
            if time.monotonic() > deadline:
                raise GenerationError(f"Video generation timed out after {timeout_seconds}s")
            time.sleep(poll_seconds)
            operation = self._retry(lambda op=operation: self._client.operations.get(op))
        if operation.error:
            raise GenerationError(f"Video generation failed: {operation.error}")
        videos = (operation.response.generated_videos if operation.response else None) or []
        if not videos or not videos[0].video:
            raise GenerationError("Video generation returned no video (likely safety-filtered)")
        video = videos[0].video
        data = video.video_bytes or self._client.files.download(file=video)
        self._record("video", model, None, units=duration_seconds)
        return data

    # --------------------------------------------------------------- helpers

    def _retry(self, call: Callable[[], R]) -> R:
        attempt = 0
        while True:
            try:
                return call()
            except errors.APIError as exc:
                if exc.code == 402 and self._switch_to_free_key():
                    continue
                if _daily_quota_hit(exc):  # waiting won't help until tomorrow
                    raise
                attempt += 1
                limit = (
                    self.settings.max_rate_limit_retries if exc.code == 429 else self.settings.max_retries
                )
                if exc.code not in RETRYABLE_CODES or attempt > limit:
                    raise
                delay = min(60.0, 2**attempt + random.random())
                if exc.code == 429:  # free tier: wait as long as the server asks
                    delay = max(delay, _retry_after(exc) or 0.0)
                log.warning("Gemini %s, retrying in %.1fs (%d/%d)", exc.code, delay, attempt, limit)
                time.sleep(delay)
            except httpx2.TransportError as exc:  # timeout, connection reset, DNS hiccup
                attempt += 1
                if attempt > self.settings.max_retries:
                    raise
                delay = min(60.0, 2**attempt + random.random())
                log.warning("Gemini network error (%s), retrying in %.1fs", type(exc).__name__, delay)
                time.sleep(delay)

    def _record(self, kind: str, model: str, usage: object | None, units: float = 0) -> None:
        if not self.ledger:
            return
        entry = {
            "ts": time.time(),
            "kind": kind,
            "model": model,
            "units": units,
            "input_tokens": getattr(usage, "prompt_token_count", None) or 0,
            # Hidden "thinking" tokens are billed as output too.
            "output_tokens": (getattr(usage, "candidates_token_count", None) or 0)
            + (getattr(usage, "thoughts_token_count", None) or 0),
        }
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def _daily_quota_hit(exc: errors.APIError) -> bool:
    """A 429 caused by a per-day quota (free tier), not a per-minute one."""
    if exc.code != 429 or not isinstance(exc.details, dict):
        return False
    for detail in exc.details.get("error", {}).get("details", []):
        for violation in detail.get("violations", []) if isinstance(detail, dict) else []:
            if "PerDay" in str(violation.get("quotaId", "")):
                return True
    return False


def _retry_after(exc: errors.APIError) -> float | None:
    """Seconds the server asks to wait (RetryInfo.retryDelay, e.g. "37s"), if it says."""
    details = (exc.details or {}).get("error", {}).get("details", []) if isinstance(exc.details, dict) else []
    for detail in details:
        delay = str(detail.get("retryDelay", "")) if isinstance(detail, dict) else ""
        if delay.endswith("s"):
            try:
                return min(float(delay[:-1]) + 1, 120.0)
            except ValueError:
                pass
    return None


def _parts(response: types.GenerateContentResponse) -> list[types.Part]:
    if not response.candidates:
        return []
    content = response.candidates[0].content
    return list(content.parts or []) if content else []


def _finish_reason(response: types.GenerateContentResponse) -> str:
    if response.prompt_feedback and response.prompt_feedback.block_reason:
        return f"blocked: {response.prompt_feedback.block_reason}"
    if response.candidates:
        return f"finish reason: {response.candidates[0].finish_reason}"
    return "empty response"


def _pcm_to_wav(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TTS_SAMPLE_RATE)
        w.writeframes(pcm)
    return buffer.getvalue()


def _mime(path: Path) -> str:
    return {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
        path.suffix.lower(), "image/png"
    )
