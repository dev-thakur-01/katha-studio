"""Built-in style presets. A reference video, if given, refines one of these instead of replacing it.

Narrator voices are named in Gemini terms; katha.voices.for_provider maps them to the
project's voice provider (e.g. Kokoro) by gender. `speed` is used by Kokoro.
"""

from __future__ import annotations

from katha.models import StyleGuide, VoiceProfile

_HINDI_STORYTELLER = (
    "You are a lively, expressive Hindi storyteller talking directly to a YouTube viewer. Speak in "
    "natural spoken Hindi (not stiff textbook Hindi), with crisp, clear diction and real energy. "
)

PRESETS: dict[str, tuple[StyleGuide, VoiceProfile]] = {
    "mythology": (
        StyleGuide(
            genre="Indian mythology story (Puranas, Ramayana, Mahabharata)",
            visual_style=(
                "cinematic hyper-detailed digital painting, epic devotional art, ornate gold "
                "jewellery and crowns, divine glow, volumetric god rays, cosmic backdrops, "
                "8k concept-art quality"
            ),
            color_palette="deep cosmic blues and purples against warm gold, saffron and crimson",
            lighting="dramatic rim light, soft divine radiance on faces, glowing particles",
            camera_language="wide establishing shots of vast cosmic scale, slow push-ins on faces "
            "for emotional beats, low angles for divine figures",
            narration_tone=_HINDI_STORYTELLER
            + "Tone: devoted yet vibrant and awe-struck, building suspense before each revelation.",
            narration_pace="lively and flowing, slowing only for big reveals",
            story_structure=[
                "hook: a startling question or image in the first 10 seconds",
                "setting: who, where and the situation",
                "rising tension: the challenge, pride or mystery",
                "revelation: the divine twist",
                "resolution and moral, tied back to the hook",
            ],
            avg_shot_seconds=6.0,
            music_mood="ambient devotional drone with tanpura, flute and soft choir",
        ),
        VoiceProfile(
            voice_name="Aoede",
            style="Say in a bright, expressive, energetic storyteller voice, full of wonder",
            speed=1.05,
        ),
    ),
    "history": (
        StyleGuide(
            genre="Indian history documentary story",
            visual_style=(
                "cinematic historical realism, matte-painting quality, period-accurate costumes, "
                "armour and architecture of the Indian subcontinent, film-still composition"
            ),
            color_palette="earthy ochres, sandstone, dusty golds, muted greens",
            lighting="natural golden-hour light, smoke and dust in the air",
            camera_language="sweeping wide shots of forts and battlefields, medium shots for "
            "dialogue, close-ups for decisions",
            narration_tone=_HINDI_STORYTELLER
            + "Tone: authoritative documentary narrator, curious and gripping.",
            narration_pace="measured, slightly faster during battles",
            story_structure=[
                "hook: the most dramatic moment, told as a teaser",
                "context: the era and the stakes",
                "the journey of events",
                "climax",
                "legacy: why it still matters",
            ],
            avg_shot_seconds=5.5,
            music_mood="cinematic orchestral with dhol and shehnai accents",
        ),
        VoiceProfile(
            voice_name="Kore", style="Say in a gripping, confident, energetic documentary voice", speed=1.05
        ),
    ),
    "story": (
        StyleGuide(
            genre="Indian book or folk story (Panchatantra, Jataka, classic literature)",
            visual_style=(
                "rich storybook illustration, painterly 2.5D animation look, expressive "
                "characters, Indian village and palace settings, consistent character design"
            ),
            color_palette="warm, vibrant, slightly desaturated pastels",
            lighting="soft diffused daylight, warm lamp light at night",
            camera_language="medium shots that keep characters readable, gentle pans",
            narration_tone=_HINDI_STORYTELLER
            + "Tone: affectionate grandparent telling a bedtime story, playful at funny moments.",
            narration_pace="relaxed and friendly",
            story_structure=["hook", "characters", "problem", "clever turn", "moral"],
            avg_shot_seconds=6.0,
            music_mood="light folk instrumental with sitar and bansuri",
        ),
        VoiceProfile(
            voice_name="Leda", style="Say warmly, playfully and expressively, like a lively storyteller", speed=1.0
        ),
    ),
    "cricket": (
        StyleGuide(
            genre="Cricket match story and recap",
            visual_style=(
                "dynamic stylised sports illustration, cinematic stadium under floodlights, "
                "motion blur on bat and ball, generic unbranded kits (no real logos or real "
                "players' faces)"
            ),
            color_palette="floodlit greens, night-sky navy, team colours as accents",
            lighting="stadium floodlights, lens flares, crowd silhouettes",
            camera_language="low-angle hero shots of batters, wide stadium shots, "
            "freeze-frame on key deliveries",
            narration_tone=_HINDI_STORYTELLER
            + "Tone: energetic cricket storyteller, excited at boundaries and wickets.",
            narration_pace="brisk, rising to excitement on key moments",
            story_structure=[
                "hook: the turning point",
                "match setup",
                "key moments",
                "result",
                "what it means",
            ],
            avg_shot_seconds=4.5,
            music_mood="high-energy percussion with stadium ambience",
        ),
        VoiceProfile(
            voice_name="Zephyr", style="Say with high energy, like an excited cricket storyteller", speed=1.1
        ),
    ),
}


def get_preset(name: str) -> tuple[StyleGuide, VoiceProfile]:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Choose one of: {', '.join(PRESETS)}")
    style, voice = PRESETS[name]
    return style.model_copy(deep=True), voice.model_copy(deep=True)
