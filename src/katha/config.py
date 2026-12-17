"""Runtime settings, read from environment variables (prefix KATHA_) and an optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# photos = real photos/clips only (`katha media`), nothing is drawn
ImageProviderName = Literal["gemini", "local", "photos"]
VoiceProviderName = Literal["kokoro", "gemini"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KATHA_", env_file=".env", extra="ignore")

    # The key is read without the KATHA_ prefix so it matches Google's own tooling.
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    # Optional key from a Google Cloud project WITHOUT billing (free tier). Used automatically
    # when the main key runs out of prepaid credit (HTTP 402), or alone if GEMINI_API_KEY is
    # empty. Free tier covers text (planning, titles), not Gemini images or voice.
    # Several keys may be given, comma-separated: when one hits its daily quota the next takes
    # over (each must come from a different Google project; keys of one project share a quota).
    gemini_free_api_key: str = Field(default="", validation_alias="GEMINI_FREE_API_KEY")

    workspace: Path = Path("workspace")
    # Downloaded local models (Kokoro voice, FLUX images) live here, shared by all projects.
    models_dir: Path = Path("~/.cache/katha/models").expanduser()

    # ---- providers (defaults for new projects; each project stores its own choice) ----------
    # Images: "gemini" (paid, best consistency) or "local" (FLUX.2-klein on this Mac, free).
    image_provider: ImageProviderName = "gemini"
    # Voice: "kokoro" (open-source Hindi voices on this Mac, free) or "gemini" (paid).
    voice_provider: VoiceProviderName = "kokoro"
    # Narrator for new projects, overriding the preset's: a voice id of the project's voice
    # provider (e.g. hf_beta for Kokoro, Aoede for Gemini) and a speaking rate (Kokoro only).
    narrator_voice: str = ""
    narrator_speed: float = 0.0
    # Clean up every voice line (cut rumble, lift clarity, even out loudness) so narration sounds
    # crisp over the music. Set false to keep the raw TTS audio.
    voice_polish: bool = True

    # ---- Gemini ---------------------------------------------------------------------------
    api_version: str = "v1beta"
    # Model names change often; override any of these from the environment.
    text_model: str = "gemini-3.8-flash"
    # Free tier allows ~20 requests per model per day. When the text model hits that daily
    # limit, the next of these that the key can use takes over (comma-separated in env).
    text_fallback_models: list[str] = [
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    # Planning is a few short calls; "low" thinking keeps hidden reasoning tokens (billed as
    # output) small. Only sent to models that support it (Gemini 3+).
    text_thinking_level: str = "low"
    # 2.5 Flash Image is the cheapest image model with reference-image support.
    image_model: str = "gemini-2.5-flash-image"
    # 2.5 TTS follows a short delivery direction ("Say slowly, reverently: ..."), which suits
    # storytelling. 3.x TTS reads any direction aloud: set tts_follows_directions=false with it.
    tts_model: str = "gemini-2.5-flash-preview-tts"
    tts_follows_directions: bool = True
    video_model: str = "veo-3.0-fast-generate-001"

    # ---- local models ---------------------------------------------------------------------
    local_image_model: str = "flux2-klein-4b"  # Apache-2.0: commercial use allowed
    local_image_quantize: int = 8
    local_image_steps: int = 4
    # The local edit model copies a location reference almost pixel for pixel and pastes people
    # over it (same background in every shot, figures cut by pillars). Off: the location is
    # described in words instead, so each shot is composed fresh.
    local_location_reference: bool = False

    # ---- cost control ---------------------------------------------------------------------
    # One new picture roughly every this many seconds; the lines in between reuse it with a
    # different camera move. Higher = fewer images = cheaper.
    image_seconds: float = 12.0
    # Shots marked `hero` are animated with AI video only up to this many per project.
    max_ai_video_shots: int = 0

    # Output format
    width: int = 1920
    height: int = 1080
    fps: int = 30

    # Audio mastering targets (YouTube normalises to roughly -14 LUFS)
    loudness_lufs: float = -14.0
    music_volume_db: float = -22.0

    # Approximate paid-tier list prices in USD, used only for estimates. Check your real bill in
    # Google Cloud Billing > Reports (group by SKU) and correct these if they differ.
    price_text_input_per_m: float = 0.30
    price_text_output_per_m: float = 2.50
    price_image: float = 0.039
    price_tts_per_minute: float = 0.015
    price_video_per_second: float = 0.15
    usd_to_inr: float = 88.0

    max_retries: int = 4
    # One Gemini request may take this long before it is abandoned and retried (watching a
    # long reference video is the slowest call).
    request_timeout_seconds: float = 600.0
    # When every text model answers "overloaded" (503), wait this long and try them all again,
    # up to this many times (6 x 5 min = 30 min) before giving up.
    overload_wait_seconds: float = 300.0
    overload_rounds: int = 6
    # Free-tier rate limits (429) can need a minute or more; retry those this many times.
    max_rate_limit_retries: int = 10
    # Scenes rendered in parallel. Keep 1 on the Gemini free tier and with local models.
    workers: int = 1
    # Silence added after each line so narration doesn't feel rushed between shots.
    shot_tail_seconds: float = 0.5
    # Length of a shot with no narration.
    silent_shot_seconds: float = 2.5


@lru_cache
def get_settings() -> Settings:
    return Settings()
