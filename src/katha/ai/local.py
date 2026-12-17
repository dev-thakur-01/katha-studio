"""Free, on-device generation on Apple Silicon. Both models are licensed for commercial use.

- KokoroSpeech: Kokoro-82M (Apache-2.0), Hindi voices hm_omega / hm_psi / hf_alpha / hf_beta.
  About 5x faster than real time on an M-series CPU. Needs `brew install espeak-ng`.
- LocalImages: FLUX.2-klein-4B (Apache-2.0) via mflux. Takes reference images, so character
  sheets keep characters on-model. One-time download of the weights from Hugging Face.

Model weights are loaded once and reused for every call in a run.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
import time
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from katha.config import Settings

log = logging.getLogger(__name__)

KOKORO_FILES = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}

# FLUX image sizes must be multiples of 16; ~1 megapixel keeps generation fast.
SIZES = {"16:9": (1344, 768), "9:16": (768, 1344), "1:1": (1024, 1024)}
MAX_LOCAL_REFERENCES = 4


def _record(ledger: Path | None, kind: str, model: str, units: float) -> None:
    if ledger:
        entry = {
            "ts": time.time(),
            "kind": kind,
            "model": f"local:{model}",
            "units": units,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        with ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


class KokoroSpeech:
    def __init__(self, settings: Settings, ledger: Path | None = None) -> None:
        self.settings, self.ledger = settings, ledger
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from kokoro_onnx import Kokoro  # imported lazily: optional dependency

            folder = self.settings.models_dir / "kokoro"
            folder.mkdir(parents=True, exist_ok=True)
            for name, url in KOKORO_FILES.items():
                target = folder / name
                if not target.exists():
                    log.info("Downloading Kokoro voice model %s (one-time)", name)
                    tmp = target.with_suffix(".part")
                    urllib.request.urlretrieve(url, tmp)
                    tmp.replace(target)
            self._model = Kokoro(str(folder / "kokoro-v1.0.onnx"), str(folder / "voices-v1.0.bin"))
        return self._model

    def synthesize_speech(
        self, text: str, *, voice_name: str, style: str, language: str, speed: float = 1.0
    ) -> bytes:
        lang = "hi" if language.lower().startswith("hi") else "en-us"
        with self._lock:  # onnxruntime session is shared
            samples, rate = self._load().create(text, voice=voice_name, speed=speed, lang=lang)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm)
        _record(self.ledger, "tts", "kokoro", round(len(samples) / rate, 2))
        return buffer.getvalue()


class LocalImages:
    """FLUX.2-klein in two variants: text-to-image (character sheets, location plates) and edit
    (shots drawn from reference images). Only one is kept in memory at a time (~10 GB each), and
    the pipeline groups calls so the swap happens about once per run.

    MLX binds a loaded model to the thread that loaded it, so every load and generation runs on
    one dedicated thread, whichever thread asks (render workers, then the main thread for the
    thumbnail). That also serialises generations: the GPU is the bottleneck anyway."""

    def __init__(self, settings: Settings, ledger: Path | None = None) -> None:
        self.settings, self.ledger = settings, ledger
        self._model = None
        self._kind: str | None = None
        self._mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")

    def _load(self, kind: str):
        if self._kind != kind:
            import gc

            import mlx.core as mx
            from mflux.models.common.config.model_config import ModelConfig
            from mflux.models.flux2.variants import Flux2Klein, Flux2KleinEdit

            self._model = None  # free the other variant before loading this one
            gc.collect()
            mx.clear_cache()
            log.info("Loading %s (%s)", self.settings.local_image_model, kind)
            cls = Flux2KleinEdit if kind == "edit" else Flux2Klein
            self._model = cls(
                model_config=ModelConfig.from_name(self.settings.local_image_model),
                quantize=self.settings.local_image_quantize,
            )
            self._kind = kind
        return self._model

    def generate_image(
        self, prompt: str, *, references: list[tuple[str, Path]] | None = None, aspect_ratio: str = "16:9"
    ) -> bytes:
        references = (references or [])[:MAX_LOCAL_REFERENCES]
        width, height = SIZES.get(aspect_ratio, SIZES["16:9"])
        # Edit models identify references by their order, so say which image is which.
        if references:
            legend = " ".join(f"Image {i + 1} is {label}." for i, (label, _) in enumerate(references))
            prompt = f"{legend}\n{prompt}"
        # Same prompt -> same seed, so a re-run reproduces the image instead of a new variation.
        seed = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
        common = dict(
            seed=seed,
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=self.settings.local_image_steps,
        )
        paths = [path for _, path in references]
        result = self._mlx.submit(self._generate, common, paths).result()
        buffer = io.BytesIO()
        result.image.save(buffer, format="PNG")
        _record(self.ledger, "image", self.settings.local_image_model, 1)
        return buffer.getvalue()

    def _generate(self, common: dict, paths: list[Path]):
        """Runs on the MLX thread only."""
        if paths:
            return self._load("edit").generate_image(**common, image_paths=paths)
        return self._load("txt2img").generate_image(**common)
