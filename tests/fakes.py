"""A stand-in for GeminiClient that returns canned plans, solid-colour images and tones, so the
whole pipeline can run offline in tests without an API key or cost."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

from PIL import Image

from katha.models import Location, Motion, StyleGuide, YouTubeMetadata
from katha.pipeline.media import Assignment, Assignments, Description, Descriptions, SearchQueries
from katha.pipeline.plan import Bible, CharacterDraft, SceneOutline, ShotDraft, ShotList

SCRIPT = (
    "ब्रह्मा जी द्वारका पहुँचे। उन्हें लगा वे ही अकेले ब्रह्मा हैं।\n"
    "कृष्ण मुस्कुराए और पूछा, कौन से ब्रह्मा? तभी असंख्य ब्रह्मा प्रकट हो गए।"
)


class FakeAI:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.reuse_second_shot = False
        self.media_for: dict[str, str] = {}  # shot id -> media id that match() should return

    def generate_json(self, prompt, schema, **_):
        self.calls.append(("json", schema.__name__))
        if schema is Bible:
            return Bible(
                title="अनगिनत ब्रह्मा",
                logline="Brahma learns he is one of countless creators.",
                characters=[
                    CharacterDraft(
                        id="krishna",
                        name="Krishna",
                        role="the Supreme Lord",
                        visual_description="youthful, blue skin",
                        wardrobe="yellow silk",
                        speaks=True,
                        voice_gender="male",
                    ),
                    CharacterDraft(
                        id="brahma",
                        name="Brahma",
                        role="the creator",
                        visual_description="four faces, white beard",
                        wardrobe="red robes",
                        speaks=False,
                    ),
                ],
                locations=[Location(id="dwarka", name="Dwarka", description="golden palace by the sea")],
                scenes=[
                    SceneOutline(
                        id="sc01",
                        title="Arrival",
                        location_id="dwarka",
                        time_of_day="dawn",
                        mood="proud",
                        first_passage=1,
                        last_passage=1,
                    ),
                    SceneOutline(
                        id="sc02",
                        title="Revelation",
                        location_id="dwarka",
                        time_of_day="dawn",
                        mood="awe",
                        first_passage=2,
                        last_passage=2,
                    ),
                ],
            )
        if schema is ShotList:
            scene_id = "sc01" if "Arrival" in prompt else "sc02"
            if self.reuse_second_shot and scene_id == "sc01":
                # Second shot continues the first: same picture, same character, same motion
                # (the planner must change the motion).
                return ShotList(
                    shots=[
                        ShotDraft(
                            id="sc01_01",
                            narration="ब्रह्मा जी द्वारका पहुँचे।",
                            characters=["brahma"],
                            visual_prompt="Brahma arrives",
                            motion=Motion.PUSH_IN,
                        ),
                        ShotDraft(
                            id="sc01_02",
                            narration="उन्हें बड़ा गर्व था।",
                            characters=["brahma"],
                            visual_prompt="Brahma arrives",
                            motion=Motion.PUSH_IN,
                            new_image=False,
                        ),
                    ]
                )
            return ShotList(
                shots=[
                    ShotDraft(
                        id=f"{scene_id}_01",
                        narration="ब्रह्मा जी द्वारका पहुँचे।",
                        characters=["brahma"],
                        visual_prompt="Brahma arrives",
                        motion=Motion.PUSH_IN,
                    ),
                    ShotDraft(
                        id=f"{scene_id}_02",
                        narration="कौन से ब्रह्मा?",
                        speaker="krishna",
                        characters=["krishna"],
                        visual_prompt="Krishna smiles",
                        motion=Motion.PAN_LEFT,
                        hero=True,
                    ),
                ]
            )
        if schema is YouTubeMetadata:
            return YouTubeMetadata(title="T", description="D", tags=["a"], thumbnail_prompt="P")
        if schema is SearchQueries:
            return SearchQueries(queries=["Dwarka"])
        if schema is Descriptions:
            count = len(_.get("extra_parts") or [])
            return Descriptions(
                items=[Description(index=i, shows=f"item {i}", relevant=True) for i in range(count)]
            )
        if schema is Assignments:
            return Assignments(
                assignments=[Assignment(shot_id=s, media_id=m) for s, m in self.media_for.items()]
            )
        if schema is StyleGuide:
            raise AssertionError("reference analysis should not run without a URL")
        raise AssertionError(f"unexpected schema {schema}")

    def generate_image(self, prompt, *, references=None, aspect_ratio="16:9") -> bytes:
        self.calls.append(("image", ",".join(label for label, _ in references or [])))
        for _, path in references or []:
            assert Path(path).exists(), f"reference missing: {path}"
        buffer = io.BytesIO()
        Image.new("RGB", (1344, 768), (40, 60, 120)).save(buffer, "PNG")
        return buffer.getvalue()

    def synthesize_speech(self, text, *, voice_name, style, language, speed=1.0) -> bytes:
        self.calls.append(("tts", voice_name))
        rate, seconds = 24_000, 1.2
        frames = b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / rate)))
            for i in range(int(rate * seconds))
        )
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(frames)
        return buffer.getvalue()

    def generate_video(self, *args, **kwargs) -> bytes:
        raise AssertionError("AI video must not run when the budget is 0")
