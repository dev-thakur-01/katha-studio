"""All prompt text in one place, so tone and rules can be tuned without touching pipeline code."""

from __future__ import annotations

from katha.models import Character, Location, Scene, Shot, StyleGuide

# --------------------------------------------------------------------------- reference analysis

REFERENCE_ANALYSIS = """
Watch this video and describe its STYLE so that a different team can make an ORIGINAL video in a
similar genre and format. Describe the craft only:
- genre and audience;
- visual style (medium, rendering, level of detail), colour palette, lighting;
- camera language: typical framing, camera moves, average shot length in seconds;
- narration: tone, pace, emotional arc, whether narrator-led or dialogue-led;
- story structure as ordered beats (how it hooks, builds and pays off);
- music mood.

Do NOT transcribe or paraphrase its narration, do NOT list its specific story events, and do NOT
name its creator or channel. The output is a style guide, not a summary.

Use this preset as the starting point and change only what the video clearly does differently:
{preset_json}
""".strip()

# --------------------------------------------------------------------------- planning

PLANNER_SYSTEM = """
You are the story editor and art director of an Indian YouTube channel that makes narrated,
illustrated story videos (mythology, history, book stories, cricket). You turn a script into a
production plan that an image model and a voice model can execute shot by shot.

Rules that always apply:
- Respect Indian cultural, religious and historical detail. Deities follow their traditional
  iconography (e.g. Krishna: blue skin, peacock feather in a golden crown, yellow pitambar,
  flute; Brahma: four bearded faces, lotus seat). Never mock or sexualise sacred figures.
- Never depict a real living person's likeness (e.g. real cricketers): use unnamed, generic
  characters described by role ("the Indian captain") and unbranded kits.
- No text, captions, logos or watermarks inside any image.
""".strip()

BIBLE = """
Read the SCRIPT below and produce the production bible: the cast, the recurring locations and the
scene outline. Narration language: {language}.

Write every visual field (`visual_description`, `wardrobe`, location `description`) in
ENGLISH, because they are fed to an image model. `title`, `logline`, character `name` and
scene `title` may be in the narration language.

Characters (everyone who appears on screen, including crowds that recur as a group):
- `id`: short snake_case, e.g. `krishna`, `brahma`.
- `visual_description`: a precise, fixed description that an illustrator could draw identically
  a hundred times: apparent age (required), build and height, skin tone, face shape, eyes, nose,
  hair or beard, and 1-2 signature features. Concrete words only, no metaphors.
- `wardrobe`: fixed costume and ornaments. Give each main character ONE dominant colour that no
  other main character uses, so viewers can tell them apart at a glance.
- `voice`: leave null unless the character speaks dialogue in the script.

Locations: every place used by more than one shot, each with a fixed, concrete description
(architecture, terrain, key objects, scale).

Scenes: the SCRIPT is given as numbered passages. Split it into scenes in story order (a new
scene when the place or time changes, or every few minutes of narration). For each scene give
the location id, a time of day, a mood, and the `first_passage` and `last_passage` numbers it
covers. Scenes must cover every passage from 1 to the last, in order, with no gaps or overlaps.

STYLE GUIDE:
{style_json}

SCRIPT:
{script}
""".strip()

SHOTS = """
Break this scene into shots. Narration language: {language}.

Narration:
- {narration_rule}
- Split the narration into shots of about {words_per_shot} words each (about
  {shot_seconds:.0f} seconds when spoken). Split at natural pauses, never mid-phrase.
- `speaker` is "narrator" unless a character speaks a line of dialogue, then that character's id.
  A line of dialogue gets its own shot showing the speaker.

Visuals:
- `visual_prompt`: what the frame shows, in English: subject, action, pose, expression,
  composition and shot size (wide / medium / close-up). Name characters by their name. Do NOT
  describe art style or lighting (added automatically). One clear idea per frame.
- `characters`: ids of EVERY character visible in the frame, and only them. Use only ids from
  the cast list.
- Vary shot sizes: open the scene wide, then move closer as emotion rises.
- `motion`: the camera move over the still: push_in for emotion or revelation, pull_out to
  reveal scale, pan_left/pan_right to travel across a wide scene, pan_up for towering subjects,
  static rarely.
- `new_image`: pictures are the expensive part, so draw a NEW picture only about once every
  {shots_per_image} shots. Set new_image=false when the shot continues the previous shot's
  subject and setting (its picture is reused with a different camera move); its visual_prompt
  should then describe that same picture. Set true when the subject, characters or place
  changes, and always for the first shot.
- `hero`: true only for the 1-2 most spectacular moments in the whole video, where real
  animation would add a lot (e.g. a cosmic transformation). Default false.
- Shot ids: "{scene_id}_01", "{scene_id}_02", ...

CAST:
{cast}

SCENE "{scene_title}" at {location_name}: {location_description}
Time of day: {time_of_day}. Mood: {mood}.

SCENE SCRIPT:
{excerpt}
""".strip()

KEEP_WORDING = (
    "This is the creator's own script: keep its wording. Only fix obvious typos and translate "
    "into the narration language if it is written in another language."
)
REWRITE_WORDING = (
    "Rewrite it as polished, original spoken narration in the narration language, in the style "
    "guide's tone, keeping every story event. Do not copy sentences from any other source."
)

REPAIR = """
Your previous answer had these problems:
{issues}

Return the complete corrected JSON, fixing every problem and changing nothing else.
Previous answer:
{previous}
""".strip()

# --------------------------------------------------------------------------- images


def character_sheet(character: Character, style: StyleGuide) -> str:
    return f"""
Character reference sheet for an illustrated story. One image showing the SAME character four
times, side by side, left to right: head-and-shoulders portrait, full body from the front, full
body from the side, full body from the back. Identical face, body, costume and colours in all
four views. Neutral expression, relaxed standing pose, plain light-grey studio background,
even soft lighting, no other people, no props, flames, smoke or effects, no text or labels.

Character: {character.name} ({character.role}).
Appearance: {character.visual_description}
Costume: {character.wardrobe}

Art style: {style.visual_style}. Palette: {style.color_palette}.
Avoid: {style.negative_prompt}.
""".strip()


def location_plate(location: Location, style: StyleGuide) -> str:
    return f"""
Establishing background plate for an illustrated story: {location.name}.
{location.description}
Wide shot, no people or animals, no text. This image will be reused as the reference for every
shot set here, so show the space clearly.

Art style: {style.visual_style}. Palette: {style.color_palette}. Lighting: {style.lighting}.
Avoid: {style.negative_prompt}.
""".strip()


def shot_image(
    shot: Shot,
    scene: Scene,
    location: Location | None,
    cast: list[Character],
    style: StyleGuide,
    has_location_ref: bool,
) -> str:
    lines = [f"A single 16:9 frame from an illustrated story video. {shot.visual_prompt}", ""]
    if location:
        where = f"Setting: {location.name}. {location.description}"
        if has_location_ref:
            where += " Match the environment in its reference image."
        lines.append(where)
    lines.append(f"Time of day: {scene.time_of_day or 'as fits the scene'}. Mood: {scene.mood}.")
    if cast:
        lines.append("")
        lines.append(
            "Characters in this frame (match each one's reference image exactly: same "
            "face, age, skin tone, hair, costume and colours):"
        )
        for c in cast:
            lines.append(f"- {c.name}: {c.visual_description} Wearing: {c.wardrobe}")
        names = ", ".join(c.name for c in cast)
        lines.append(f"Only these characters appear: {names}. Do not add any other people.")
        lines.append(
            "Each character appears exactly ONCE: a reference sheet shows one person from several "
            "angles, never several people."
        )
    else:
        lines.append("No people in this frame.")
    lines += [
        "",
        "Composition: a fresh, natural camera angle for this moment, not a copy of any reference "
        "image's layout. Characters belong in the scene: matching perspective, scale and light, "
        "soft contact shadows, no glow or cut-out edges. Nothing in the foreground (pillars, "
        "trees, objects) cuts through a person. The main subject is sharp and clearly separated "
        "from the background, which is slightly soft for depth.",
        "",
        f"Art style: {style.visual_style}. Palette: {style.color_palette}. Lighting: {style.lighting}.",
        f"Avoid: {style.negative_prompt}, text, captions.",
    ]
    return "\n".join(lines)


def shot_motion(shot: Shot, cast: list[Character]) -> str:
    """Prompt for animating a keyframe with AI video."""
    identity = " ".join(f"{c.name}: {c.visual_description}" for c in cast)
    return (
        f"{shot.visual_prompt} Subtle, cinematic motion: natural movement of hair, cloth and "
        f"particles, a slow camera {shot.motion.value.replace('_', ' ')}. Keep every character's "
        f"face, costume and colours exactly as in the first frame; no new characters, no text. "
        f"{identity}"
    ).strip()


# --------------------------------------------------------------------------- publishing

METADATA = """
Write YouTube metadata for this video. Audience: Indian viewers; language: {language}.
- `title`: under 90 characters; a curiosity-driven hook in the narration language, followed by
  " | " and a short English version. No clickbait the video doesn't deliver.
- `description`: 3 short paragraphs in the narration language (hook, what the story covers, a
  reflective line), then 5-8 relevant hashtags. Chapters are appended automatically; don't add.
- `tags`: 15 search tags, mixing the narration language and English.
- `thumbnail_prompt`: an English image prompt for a bold, high-contrast thumbnail with the main
  character large and expressive. No text in the image (the title is added separately).

- Do not reuse or closely imitate this other video's title or its hook phrase: {avoid_title}

Logline: {logline}
Characters: {characters}
Scenes: {scenes}
""".strip()

# --------------------------------------------------------------------------- script writing

# How every script should sound: lively and clear, never a flat recital.
NARRATION_STYLE = """
- Sound alive, like a gripping storyteller speaking TO the viewer: use "आप"/"सोचिए"/"ज़रा
  कल्पना कीजिए", rhetorical questions, and exclamations at big moments.
- Short, clear sentences (mostly under 15 words), one idea each. Everyday spoken words; avoid
  heavy Sanskritised or textbook phrasing unless a character speaks it.
- Punctuation drives the voice: use "?" for questions, "!" for surprise or awe, "..." before a
  reveal, and commas where a speaker would breathe.
- Keep momentum: end most paragraphs with a hook into the next ("लेकिन असली कहानी तो अब शुरू
  होती है...").
""".strip()


WRITE_SCRIPT = """
Write an ORIGINAL narration script for a YouTube story video.

Topic: {topic}
Genre and style: {genre}. Tone: {tone}
Language: {language}. Length: about {words} words (about {minutes} minutes spoken).

Requirements:
- A complete story with a clear beginning, middle and end; never stop mid-story.
- Follow this structure: {structure}.
- Open with a hook in the first two sentences; close with a satisfying ending that pays off
  the hook (and a short reflective line or moral if the genre suits it).
- Spoken, natural language for narration. A few lines of dialogue are welcome, written as:
  Name: "line".
{narration_style}
- End with one clear, practical takeaway the viewer can apply in their own life, then one short
  question inviting them to answer in the comments.
- Retell traditional or historical material in your own words; do not copy any existing
  script, book passage, song or video narration.
- Plain text only: no headings, scene labels, stage directions or emojis.
""".strip()

# --------------------------------------------------------------------------- reference adaptation

REFERENCE_STORY = """
Watch this whole video. A different team will make their OWN video telling the same underlying
story (for traditional or historical material, which is free to retell) in their own words.
Give them two things:

1. `style`: its CRAFT only (visual style, palette, lighting, camera language, narration tone and
   pace, structure, music mood). Set `avg_shot_seconds` between 4 and 8: the new video is
   illustrated and needs a new shot every few seconds, even if the reference holds one picture
   much longer. Start from this preset and change only what
   the video clearly does differently:
{preset_json}
   Also pick `preset`: the closest of {presets}.

2. `story`: the plot as a list of beats, in order, covering the WHOLE video from start to end.
   - `event`: what happens, in your own neutral words. Never quote or closely paraphrase the
     narration; no dialogue lines; no distinctive phrases or catchlines from the video.
   - `approx_seconds`: how long the video spends on this beat (they must add up to the video's
     duration).
   - `creator_invention`: true if the beat is the video creator's own invention rather than part
     of the traditional/historical story (an invented character, joke, modern framing, or the
     channel's own commentary). The new team will replace those with their own ideas.
   - Use 15-40 beats so the full depth of the story is captured.
   Also give the total `duration_seconds`, the narration `language` (BCP-47), the characters
   (name, role, brief look) and how the story ends.

Do not name the channel or creator.
""".strip()

NEW_STORY = """
A team is making an ORIGINAL story video. They borrow only the pacing and length of a reference
video; the STORY is a different one, chosen by the creator:
{story}

Plan that story as beats, in order, from start to end.
- Tell the traditional/historical version of this story (scripture, epic or history), not events
  from any other story. Do not add characters or battles that are not part of it.
- `event`: what happens, in neutral words; no dialogue lines.
- `approx_seconds`: time spent on the beat; together they add up to about {seconds:.0f} seconds.
- `creator_invention`: false for every beat.
- Use about {beats} beats.
Also give `duration_seconds` ({seconds:.0f}), `language` ({language}), the characters (name, role,
brief look) and how the story ends.
""".strip()

SCRIPT_PART = """
You are writing PART {part} of {parts} of an ORIGINAL narration script for a YouTube story video.
Language: {language}. Genre: {genre}. Tone: {tone}

The full story, beat by beat (context only):
{all_beats}

THIS PART must cover only these beats, in order:
{part_beats}

{previous}
Creator's notes and tweaks (follow them): {notes}

Write about {words} words for this part. Give it real depth: vivid scenes, characters' thoughts
and feelings, short lines of dialogue (written as Name: "line"), and traditional context, so
it is never thin. Do not pad or repeat yourself.

Rules:
- Every sentence in your own words. The beats are a list of events, not text to paraphrase.
- Beats marked [creator invention] belong to another creator: replace each with a fresh idea of
  your own that serves the same purpose in the story.
- {position_rule}
{narration_style}
- Plain spoken narration only: no headings, labels, stage directions or emojis.
""".strip()
