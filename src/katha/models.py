"""Domain model. One `Project` is saved as workspace/<slug>/project.json and is the single source
of truth: every stage reads it, adds what it produced, and saves it, so a run can stop and resume
without paying for the same generation twice.

Two kinds of fields live here:
- *plan* fields, written by the LLM and safe for you to hand-edit before rendering;
- *artifact* fields (paths, durations), filled in by the render stages.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from katha.config import ImageProviderName, VoiceProviderName

NARRATOR = "narrator"


class Motion(StrEnum):
    """Camera move applied to a still image when it is turned into a clip."""

    PUSH_IN = "push_in"
    PULL_OUT = "pull_out"
    PAN_LEFT = "pan_left"
    PAN_RIGHT = "pan_right"
    PAN_UP = "pan_up"
    PAN_DOWN = "pan_down"
    STATIC = "static"


class StyleGuide(BaseModel):
    """How the video should look and sound. Comes from a preset or from analysing a reference
    video; it captures *style* only, never the reference's script or images."""

    genre: str = Field(description="e.g. 'Hindu mythology story', 'Indian history documentary'.")
    visual_style: str = Field(
        description="Art direction appended to every image prompt: medium, rendering, detail level."
    )
    color_palette: str
    lighting: str
    camera_language: str = Field(description="Typical framing and camera moves.")
    narration_tone: str = Field(description="Delivery instruction for the narrator voice.")
    narration_pace: str = Field(description="e.g. 'slow and deliberate, pauses after reveals'.")
    story_structure: list[str] = Field(
        default_factory=list, description="Ordered beats, e.g. hook, setup, conflict, climax, moral."
    )
    avg_shot_seconds: float = 6.0
    music_mood: str = ""
    negative_prompt: str = Field(
        default="text, watermark, logo, subtitles, extra fingers, deformed hands, blurry",
        description="Things every image must avoid.",
    )


class VoiceProfile(BaseModel):
    """A fixed voice. Reusing the same profile on every line is what keeps audio consistent."""

    voice_name: str = Field(description="Voice id of the voice provider, e.g. 'Charon' or 'hm_omega'.")
    style: str = Field(description="Short delivery direction (used by Gemini voices).")
    speed: float = Field(default=1.0, description="Speaking rate (used by Kokoro voices).")


class Character(BaseModel):
    id: str = Field(description="Short snake_case id used to reference the character in shots.")
    name: str
    role: str
    visual_description: str = Field(
        description="Canonical look: age, build, skin tone, face, hair, signature features. "
        "Injected word-for-word into every image prompt the character appears in."
    )
    wardrobe: str = Field(description="Canonical clothing and ornaments.")
    voice: VoiceProfile | None = Field(
        default=None, description="Only needed if the character speaks dialogue."
    )
    # artifact
    reference_image: str | None = None


class Location(BaseModel):
    id: str
    name: str
    description: str = Field(description="Canonical description reused in every shot set here.")


class Shot(BaseModel):
    id: str
    narration: str = Field(description="Exact words spoken over this shot (may be empty).")
    speaker: str = Field(default=NARRATOR, description="'narrator' or a character id.")
    characters: list[str] = Field(default_factory=list, description="Character ids visible.")
    visual_prompt: str = Field(
        description="What the frame shows: subject, action, composition. No style words."
    )
    motion: Motion = Motion.PUSH_IN
    hero: bool = Field(default=False, description="Worth animating with AI video if budget allows.")
    new_image: bool = Field(
        default=True,
        description="False = reuse the previous shot's picture with a different camera move "
        "(saves an image generation).",
    )
    media: str | None = Field(
        default=None, description="A real photo or clip from media/ used instead of a drawn picture."
    )
    media_start: float = 0.0  # where a clip starts inside a media video, seconds
    # artifacts
    image: str | None = None
    audio: str | None = None
    audio_seconds: float | None = None
    clip: str | None = None


class Scene(BaseModel):
    id: str
    title: str
    location_id: str
    time_of_day: str = ""
    mood: str = ""
    shots: list[Shot]


class Screenplay(BaseModel):
    title: str
    language: str = Field(description="BCP-47 code of the narration, e.g. 'hi-IN'.")
    logline: str
    characters: list[Character]
    locations: list[Location]
    scenes: list[Scene]

    def character(self, char_id: str) -> Character | None:
        return next((c for c in self.characters if c.id == char_id), None)

    def location(self, loc_id: str) -> Location | None:
        return next((loc for loc in self.locations if loc.id == loc_id), None)

    def all_shots(self) -> list[tuple[Scene, Shot]]:
        return [(scene, shot) for scene in self.scenes for shot in scene.shots]


class YouTubeMetadata(BaseModel):
    title: str
    description: str
    tags: list[str]
    thumbnail_prompt: str


class Project(BaseModel):
    slug: str
    title: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    language: str = "hi-IN"
    source_script: str
    reference_url: str | None = None
    reference_title: str | None = Field(default=None, description="Kept so our title avoids it.")
    notes: str = Field(default="", description="Your tweaks, applied when the script is written.")
    style_preset: str = "mythology"
    style: StyleGuide | None = None
    narrator: VoiceProfile | None = None
    screenplay: Screenplay | None = None
    metadata: YouTubeMetadata | None = None
    music: str | None = Field(default=None, description="Path to a royalty-free music bed.")
    # Defaults describe projects saved before providers existed (all Gemini). New projects get
    # their providers from settings / `katha new --images --voice`.
    image_provider: ImageProviderName = "gemini"
    voice_provider: VoiceProviderName = "gemini"
    ai_video_shots_used: int = 0
