"""Turn a reference YouTube video into an ORIGINAL script of the same story and length.

Gemini watches the video once (low resolution, a few frames a second: about ₹1-2 for a
15-20 minute video) and returns only:
- its style, which refines a preset;
- its story as a list of beats in neutral words, with timings, flagging the creator's own
  inventions.
No transcript is taken. The script is then written fresh, part by part, so a long reference
gets a script of the same length and depth. Retelling a traditional/historical story is fine;
copying a creator's wording, or their own inventions, is not, and those are replaced.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Literal

from pydantic import BaseModel, Field

from katha.ai import prompts
from katha.models import StyleGuide
from katha.pipeline.context import Context
from katha.pipeline.plan import WORDS_PER_SECOND
from katha.presets import PRESETS, get_preset

log = logging.getLogger(__name__)

PART_SECONDS = (
    150  # write ~2.5 minutes of narration per call: long enough for flow, short enough to hit length
)


class StoryCharacter(BaseModel):
    name: str
    role: str
    look: str


class StoryBeat(BaseModel):
    event: str
    approx_seconds: float
    creator_invention: bool = False


class StoryOutline(BaseModel):
    duration_seconds: float
    language: str
    characters: list[StoryCharacter]
    beats: list[StoryBeat]
    ending: str


class ReferenceAnalysis(BaseModel):
    preset: Literal[tuple(PRESETS)]  # type: ignore[valid-type]
    style: StyleGuide
    story: StoryOutline


class PartText(BaseModel):
    text: str = Field(description="The narration for this part.")


def reference_title(url: str) -> str | None:
    """The reference's title via YouTube's public oEmbed endpoint (free), so our own metadata
    can avoid reusing it."""
    try:
        query = urllib.parse.urlencode({"url": url, "format": "json"})
        with urllib.request.urlopen(f"https://www.youtube.com/oembed?{query}", timeout=15) as r:
            return json.load(r).get("title")
    except Exception:  # noqa: BLE001 - the title is a nice-to-have
        return None


def analyse(ctx: Context, url: str) -> ReferenceAnalysis:
    style, _ = get_preset(ctx.project.style_preset)
    log.info("Watching the reference video (style + story beats)")
    analysis = ctx.ai.generate_json(
        prompts.REFERENCE_STORY.format(
            preset_json=style.model_dump_json(indent=2), presets=", ".join(PRESETS)
        ),
        ReferenceAnalysis,
        extra_parts=[ctx.ai.video_url_part(url, fps=0.2)],
        temperature=0.3,
        low_media_resolution=True,
    )
    (ctx.dir / "reference" / "analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    log.info(
        "Reference: %.0f s, %d beats (%d creator inventions)",
        analysis.story.duration_seconds,
        len(analysis.story.beats),
        sum(b.creator_invention for b in analysis.story.beats),
    )
    return analysis


def _beat_line(i: int, beat: StoryBeat) -> str:
    flag = " [creator invention]" if beat.creator_invention else ""
    return f"{i + 1}. ({beat.approx_seconds:.0f}s){flag} {beat.event}"


def _split(beats: list[StoryBeat], total_seconds: float) -> list[list[int]]:
    """Group beat indexes into parts of about PART_SECONDS each."""
    scale = total_seconds / max(1.0, sum(b.approx_seconds for b in beats))
    parts: list[list[int]] = [[]]
    acc = 0.0
    for i, beat in enumerate(beats):
        if parts[-1] and acc >= PART_SECONDS:
            parts.append([])
            acc = 0.0
        parts[-1].append(i)
        acc += beat.approx_seconds * scale
    return parts


def story_brief(notes: str) -> str:
    """The story asked for by a note starting with "STORY:", if any (else the reference's own)."""
    match = re.match(r"\s*STORY:\s*(.+)", notes or "", re.S)
    return match.group(1).strip() if match else ""


def new_story(ctx: Context, analysis: ReferenceAnalysis, brief: str) -> StoryOutline:
    """Beats for the story the creator asked for, at the reference's length; cached per project."""
    saved = ctx.dir / "reference" / "story.json"
    if saved.exists():
        return StoryOutline.model_validate_json(saved.read_text(encoding="utf-8"))
    log.info("Planning the creator's own story instead of the reference's")
    story = ctx.ai.generate_json(
        prompts.NEW_STORY.format(
            story=brief,
            seconds=analysis.story.duration_seconds,
            beats=max(15, len(analysis.story.beats)),
            language=analysis.story.language,
        ),
        StoryOutline,
        system=prompts.PLANNER_SYSTEM,
        temperature=0.5,
    )
    story.duration_seconds = analysis.story.duration_seconds
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(story.model_dump_json(indent=2), encoding="utf-8")
    log.info("Story: %d beats", len(story.beats))
    return story


def write_script(ctx: Context, analysis: ReferenceAnalysis, *, notes: str, minutes: float | None) -> str:
    brief = story_brief(notes)
    story = new_story(ctx, analysis, brief) if brief else analysis.story
    style = analysis.style
    total_seconds = (minutes * 60) if minutes else story.duration_seconds
    scale = total_seconds / max(1.0, sum(b.approx_seconds for b in story.beats))
    all_beats = "\n".join(_beat_line(i, b) for i, b in enumerate(story.beats))
    groups = _split(story.beats, total_seconds)
    texts: list[str] = []
    for n, group in enumerate(groups, start=1):
        seconds = sum(story.beats[i].approx_seconds for i in group) * scale
        words = max(60, round(seconds * WORDS_PER_SECOND))
        if n == 1:
            position = (
                "This is the opening: start by speaking straight to the viewer with a striking "
                "question or image of your own (not the reference's), then promise what they "
                "will discover."
            )
        elif n == len(groups):
            position = (
                f"This is the ending: close the story ({story.ending}) with a satisfying payoff, "
                "then one clear, practical takeaway the viewer can apply in their own life, and "
                "one short question inviting them to answer in the comments."
            )
        else:
            position = "Continue smoothly from the previous part; do not recap it."
        previous = f"The previous part ended with:\n...{texts[-1][-400:]}\n" if texts else ""
        prompt = prompts.SCRIPT_PART.format(
            part=n,
            parts=len(groups),
            language=ctx.project.language,
            genre=style.genre,
            tone=style.narration_tone,
            narration_style=prompts.NARRATION_STYLE,
            all_beats=all_beats,
            part_beats="\n".join(_beat_line(i, story.beats[i]) for i in group),
            previous=previous,
            notes=notes or "none",
            words=words,
            position_rule=position,
        )
        log.info("Writing part %d/%d (~%d words)", n, len(groups), words)
        text = ctx.ai.generate_json(prompt, PartText, system=prompts.PLANNER_SYSTEM, temperature=0.85).text
        if len(text.split()) < 0.75 * words:  # models tend to write short: ask once for the full length
            log.info("Part %d is short (%d words); expanding", n, len(text.split()))
            text = ctx.ai.generate_json(
                f"{prompt}\n\nYour draft was only {len(text.split())} words. Rewrite it at about {words} "
                f"words with more depth (scenes, feelings, dialogue), same events.\nDraft:\n{text}",
                PartText,
                system=prompts.PLANNER_SYSTEM,
                temperature=0.7,
            ).text
        texts.append(text.strip())
    return "\n\n".join(texts)
