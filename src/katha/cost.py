"""Cost estimate before rendering, and recorded usage afterwards (from usage.jsonl).

These use the approximate list prices in config.py. They cannot see your Google bill: check
Google Cloud Billing > Reports (group by SKU) for the real figure, and correct the prices in
.env if they differ. Local providers (Kokoro voice, FLUX images) cost nothing per use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from katha.config import Settings
from katha.models import Project
from katha.pipeline.plan import WORDS_PER_SECOND


@dataclass
class Estimate:
    images: int
    paid_images: int
    tts_minutes: float
    paid_tts_minutes: float
    ai_video_seconds: int
    usd: float
    inr: float

    def __str__(self) -> str:
        return (
            f"{self.images} images ({self.paid_images} paid), {self.tts_minutes:.1f} min narration "
            f"({self.paid_tts_minutes:.1f} paid), {self.ai_video_seconds}s AI video  ->  "
            f"about ₹{self.inr:.0f} (${self.usd:.2f}) at list prices"
        )


def estimate(project: Project, settings: Settings) -> Estimate:
    sp = project.screenplay
    if not sp:
        raise RuntimeError("Run `katha plan` first.")
    shots = [shot for _, shot in sp.all_shots()]
    new_pictures = sum(shot.new_image for shot in shots)
    images = len(sp.characters) + len(sp.locations) + new_pictures
    if project.image_provider == "photos":
        images = 0
    words = sum(len(shot.narration.split()) for shot in shots)
    tts_minutes = words / WORDS_PER_SECOND / 60
    heroes = min(sum(shot.hero for shot in shots), settings.max_ai_video_shots)
    paid_images = images if project.image_provider == "gemini" else 0
    paid_tts = tts_minutes if project.voice_provider == "gemini" else 0.0
    usd = (
        paid_images * settings.price_image
        + paid_tts * settings.price_tts_per_minute
        + heroes * 8 * settings.price_video_per_second
        + 0.02
    )  # planning + metadata text calls
    return Estimate(images, paid_images, tts_minutes, paid_tts, heroes * 8, usd, usd * settings.usd_to_inr)


def actual(ledger: Path, settings: Settings) -> str:
    if not ledger.exists():
        return "No usage recorded yet."
    paid: dict[str, float] = {}
    free: dict[str, float] = {}
    tokens_in = tokens_out = 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        kind = entry["kind"]
        bucket = free if entry["model"].startswith("local:") else paid
        bucket[kind] = bucket.get(kind, 0) + (entry["units"] or 1)
        if kind == "text":
            tokens_in += entry["input_tokens"]
            tokens_out += entry["output_tokens"]
    usd = (
        tokens_in / 1e6 * settings.price_text_input_per_m
        + tokens_out / 1e6 * settings.price_text_output_per_m
        + paid.get("image", 0) * settings.price_image
        + paid.get("tts", 0) / 60 * settings.price_tts_per_minute
        + paid.get("video", 0) * settings.price_video_per_second
    )
    return (
        f"Gemini: {int(paid.get('text', 0))} text calls ({tokens_in:,} in / {tokens_out:,} out tokens), "
        f"{int(paid.get('image', 0))} images, {paid.get('tts', 0) / 60:.1f} min voice, "
        f"{int(paid.get('video', 0))}s video  ->  about ₹{usd * settings.usd_to_inr:.0f} (${usd:.2f})\n"
        f"Local (free): {int(free.get('image', 0))} images, {free.get('tts', 0) / 60:.1f} min voice"
    )
