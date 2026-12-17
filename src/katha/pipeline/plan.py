"""Stage 1: script -> Screenplay. Uses only cheap text-model calls.

1. Optional: watch the reference video and refine the style preset (style only, never content).
2. Bible: cast, locations and scene outline, with each scene's slice of the script.
3. Shots, one scene at a time, so long scripts never hit output limits.
Each LLM answer is checked by plain code first; if a check fails, the model gets the list of
problems and one chance to repair its answer (the cheap "quality gate" pattern).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Literal, TypeVar

from pydantic import BaseModel, Field

from katha.ai import prompts
from katha.models import (
    NARRATOR,
    Character,
    Location,
    Motion,
    Scene,
    Screenplay,
    Shot,
    StyleGuide,
)
from katha.pipeline.context import Context
from katha.presets import get_preset
from katha.voices import assign_voices, for_provider

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

WORDS_PER_SECOND = 2.2  # comfortable Hindi storytelling pace
MIN_SHOT_SECONDS, MAX_SHOT_SECONDS = 4.0, 8.0


# ---- LLM output schemas (plan fields only; artifact fields are added later) -------------------


class CharacterDraft(BaseModel):
    id: str
    name: str
    role: str
    visual_description: str
    wardrobe: str
    speaks: bool = Field(description="True only if the character has spoken dialogue.")
    voice_gender: Literal["male", "female", "none"] = "none"


class SceneOutline(BaseModel):
    id: str = Field(description="'sc01', 'sc02', ...")
    title: str
    location_id: str
    time_of_day: str
    mood: str
    first_passage: int = Field(description="Number of the first script passage in this scene.")
    last_passage: int = Field(description="Number of the last script passage in this scene.")


class Bible(BaseModel):
    title: str
    logline: str
    characters: list[CharacterDraft]
    locations: list[Location]
    scenes: list[SceneOutline]


class Script(BaseModel):
    title: str
    script: str


class ShotDraft(BaseModel):
    id: str
    narration: str
    speaker: str = NARRATOR
    characters: list[str]
    visual_prompt: str
    motion: Motion
    hero: bool = False
    new_image: bool = True


class ShotList(BaseModel):
    shots: list[ShotDraft]


# ---- checks ----------------------------------------------------------------------------------


MAX_PASSAGE_WORDS = 70


def split_passages(script: str) -> list[str]:
    """Number-able units of the script: its lines, with long lines split at sentence ends, so the
    planner can assign scenes by passage number instead of copying the text back."""
    passages: list[str] = []
    for line in (ln.strip() for ln in script.splitlines()):
        if not line:
            continue
        sentences = [x for x in re.split(r"(?<=[।.!?])\s+", line) if x]
        chunk: list[str] = []
        for sentence in sentences:
            if chunk and len(" ".join(chunk + [sentence]).split()) > MAX_PASSAGE_WORDS:
                passages.append(" ".join(chunk))
                chunk = []
            chunk.append(sentence)
        if chunk:
            passages.append(" ".join(chunk))
    return passages


def numbered(passages: list[str]) -> str:
    return "\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))


def scene_text(outline: SceneOutline, passages: list[str]) -> str:
    return " ".join(passages[outline.first_passage - 1 : outline.last_passage])


def check_bible(bible: Bible, passages: list[str]) -> list[str]:
    issues: list[str] = []
    char_ids = [c.id for c in bible.characters]
    loc_ids = {loc.id for loc in bible.locations}
    if len(set(char_ids)) != len(char_ids):
        issues.append("Character ids must be unique.")
    if not bible.scenes:
        issues.append("There must be at least one scene.")
    expected = 1
    for scene in bible.scenes:
        if scene.location_id not in loc_ids:
            issues.append(f"Scene {scene.id} uses unknown location_id '{scene.location_id}'.")
        if scene.first_passage != expected or scene.last_passage < scene.first_passage:
            issues.append(
                f"Scene {scene.id} covers passages {scene.first_passage}-{scene.last_passage}, but it "
                f"must start at passage {expected}. Scenes must cover passages 1-{len(passages)} in "
                "order, with no gaps or overlaps."
            )
        expected = scene.last_passage + 1
    if bible.scenes and expected != len(passages) + 1:
        issues.append(f"The last scene must end at passage {len(passages)}.")
    return issues


def check_shots(shots: ShotList, bible: Bible, words_per_shot: int, scene_id: str) -> list[str]:
    issues: list[str] = []
    char_ids = {c.id for c in bible.characters}
    if not shots.shots:
        issues.append("The scene needs at least one shot.")
    for shot in shots.shots:
        if not shot.id.startswith(f"{scene_id}_"):
            issues.append(f"Shot id '{shot.id}' must start with '{scene_id}_'.")
        unknown = [c for c in shot.characters if c not in char_ids]
        if unknown:
            issues.append(f"Shot {shot.id} uses unknown character ids {unknown}.")
        if shot.speaker != NARRATOR and shot.speaker not in char_ids:
            issues.append(f"Shot {shot.id} has unknown speaker '{shot.speaker}'.")
        if shot.speaker != NARRATOR and shot.speaker not in shot.characters:
            issues.append(f"Shot {shot.id}: the speaker {shot.speaker} must be visible.")
        if len(shot.narration.split()) > words_per_shot * 2.5:
            issues.append(f"Shot {shot.id} narration is too long; split it into several shots.")
    for prev, shot in zip(shots.shots, shots.shots[1:], strict=False):
        if not shot.new_image and set(shot.characters) != set(prev.characters):
            issues.append(
                f"Shot {shot.id} reuses the previous picture (new_image=false) but shows "
                f"different characters; set new_image=true or match {prev.characters}."
            )
    return issues


def _generate_checked(
    ctx: Context,
    prompt: str,
    schema: type[T],
    check: Callable[[T], list[str]],
    *,
    system: str = prompts.PLANNER_SYSTEM,
    extra_parts: list | None = None,
) -> T:
    result = ctx.ai.generate_json(prompt, schema, system=system, extra_parts=extra_parts)
    issues = check(result)
    if issues:
        log.info("Plan check found %d issue(s); asking the model to repair", len(issues))
        repair = prompts.REPAIR.format(
            issues="\n".join(f"- {i}" for i in issues), previous=result.model_dump_json()
        )
        result = ctx.ai.generate_json(
            f"{prompt}\n\n{repair}", schema, system=system, extra_parts=extra_parts, temperature=0.3
        )
        remaining = check(result)
        if remaining:
            log.warning("Unresolved plan issues (edit project.json to fix): %s", remaining)
    return result


# ---- stage -----------------------------------------------------------------------------------


def write_script(ctx: Context, topic: str, minutes: float) -> str:
    """Write a complete, original narration script for `topic` (one cheap text call)."""
    style, _ = get_preset(ctx.project.style_preset)
    words = round(minutes * 60 * WORDS_PER_SECOND)
    result = ctx.ai.generate_json(
        prompts.WRITE_SCRIPT.format(
            topic=topic,
            genre=style.genre,
            tone=style.narration_tone,
            narration_style=prompts.NARRATION_STYLE,
            language=ctx.project.language,
            words=words,
            minutes=minutes,
            structure="; ".join(style.story_structure),
        ),
        Script,
        system=prompts.PLANNER_SYSTEM,
        temperature=0.9,
    )
    return result.script.strip()


def analyse_reference(ctx: Context, style: StyleGuide) -> StyleGuide:
    url = ctx.project.reference_url
    if not url:
        return style
    log.info("Analysing reference video for style")
    prompt = prompts.REFERENCE_ANALYSIS.format(preset_json=style.model_dump_json(indent=2))
    return ctx.ai.generate_json(prompt, StyleGuide, extra_parts=[ctx.ai.video_url_part(url)], temperature=0.3)


def plan(ctx: Context, *, rewrite: bool = False) -> Screenplay:
    project = ctx.project
    script_file = ctx.dir / "script.txt"  # edits to script.txt win over the stored copy
    if script_file.exists():
        project.source_script = script_file.read_text(encoding="utf-8").strip()
    if not project.source_script:
        raise RuntimeError(f"The script is empty. Write it in {script_file}.")
    style, narrator = get_preset(project.style_preset)
    style = project.style or analyse_reference(ctx, style)
    project.style = style
    if not project.narrator:
        s = ctx.settings
        if s.narrator_voice:
            narrator = narrator.model_copy(update={"voice_name": s.narrator_voice})
        if s.narrator_speed:
            narrator = narrator.model_copy(update={"speed": s.narrator_speed})
    project.narrator = for_provider(project.narrator or narrator, project.voice_provider)
    ctx.save()

    # Visual pacing: a new shot every 4-8 s keeps an illustrated video alive, whatever the
    # reference did (audio-story channels hold one picture for 30+ seconds).
    style.avg_shot_seconds = min(MAX_SHOT_SECONDS, max(MIN_SHOT_SECONDS, style.avg_shot_seconds))
    words_per_shot = max(6, round(style.avg_shot_seconds * WORDS_PER_SECOND))

    passages = split_passages(project.source_script)
    log.info("Planning cast, locations and scenes (%d script passages)", len(passages))
    bible = _generate_checked(
        ctx,
        prompts.BIBLE.format(
            language=project.language,
            style_json=style.model_dump_json(indent=2),
            script=numbered(passages),
        ),
        Bible,
        lambda b: check_bible(b, passages),
    )

    characters = [
        Character(
            id=c.id, name=c.name, role=c.role, visual_description=c.visual_description, wardrobe=c.wardrobe
        )
        for c in bible.characters
    ]
    speaking = {c.id: c.voice_gender for c in bible.characters if c.speaks and c.voice_gender != "none"}
    assign_voices(characters, speaking, project.narrator, project.voice_provider)

    cast_text = "\n".join(f"- {c.id}: {c.name}, {c.role}" for c in bible.characters)
    locations = {loc.id: loc for loc in bible.locations}
    scenes: list[Scene] = []
    for outline in bible.scenes:
        log.info("Planning shots for %s: %s", outline.id, outline.title)
        location = locations.get(outline.location_id)
        shot_list = _generate_checked(
            ctx,
            prompts.SHOTS.format(
                language=project.language,
                narration_rule=prompts.REWRITE_WORDING if rewrite else prompts.KEEP_WORDING,
                words_per_shot=words_per_shot,
                shots_per_image=max(1, round(ctx.settings.image_seconds / style.avg_shot_seconds)),
                shot_seconds=style.avg_shot_seconds,
                scene_id=outline.id,
                cast=cast_text,
                scene_title=outline.title,
                location_name=location.name if location else outline.location_id,
                location_description=location.description if location else "",
                time_of_day=outline.time_of_day,
                mood=outline.mood,
                excerpt=scene_text(outline, passages),
            ),
            ShotList,
            lambda s, sid=outline.id: check_shots(s, bible, words_per_shot, sid),
        )
        scenes.append(
            Scene(
                id=outline.id,
                title=outline.title,
                location_id=outline.location_id,
                time_of_day=outline.time_of_day,
                mood=outline.mood,
                shots=_vary_reused_shots([Shot(**d.model_dump()) for d in shot_list.shots]),
            )
        )

    screenplay = Screenplay(
        title=bible.title,
        language=project.language,
        logline=bible.logline,
        characters=characters,
        locations=bible.locations,
        scenes=scenes,
    )
    _cap_hero_shots(screenplay, ctx.settings.max_ai_video_shots)
    project.screenplay = screenplay
    ctx.save()
    log.info(
        "Plan saved: %d scenes, %d shots. Review/edit %s before rendering.",
        len(scenes),
        len(screenplay.all_shots()),
        ctx.dir / "project.json",
    )
    return screenplay


_MOTION_CYCLE = [Motion.PUSH_IN, Motion.PAN_RIGHT, Motion.PULL_OUT, Motion.PAN_LEFT, Motion.PAN_UP]


def _vary_reused_shots(shots: list[Shot]) -> list[Shot]:
    """The first shot of a scene always gets a new picture, and a shot that reuses the previous
    picture always moves the camera differently, so reuse never looks like a frozen frame."""
    for i, shot in enumerate(shots):
        if i == 0:
            shot.new_image = True
        elif not shot.new_image and shot.motion == shots[i - 1].motion:
            nxt = (_MOTION_CYCLE.index(shot.motion) + 1) if shot.motion in _MOTION_CYCLE else 0
            shot.motion = _MOTION_CYCLE[nxt % len(_MOTION_CYCLE)]
    return shots


def _cap_hero_shots(screenplay: Screenplay, limit: int) -> None:
    """Keep at most `limit` hero shots (the first ones in story order)."""
    kept = 0
    for _, shot in screenplay.all_shots():
        if shot.hero:
            kept += 1
            shot.hero = kept <= limit


def summary(screenplay: Screenplay) -> str:
    data = {
        "title": screenplay.title,
        "characters": [
            f"{c.id} ({c.voice.voice_name if c.voice else 'silent'})" for c in screenplay.characters
        ],
        "scenes": [f"{s.id}: {s.title} ({len(s.shots)} shots)" for s in screenplay.scenes],
    }
    return json.dumps(data, ensure_ascii=False, indent=2)
