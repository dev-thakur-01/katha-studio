"""Stage 4: join the clips into the final video and prepare everything needed to upload it.

output/
  final.mp4        mastered video (music bed ducked under narration, loudness-normalised)
  final.srt        captions with exact timings (upload to YouTube as subtitles)
  metadata.json    title, description (with chapters), tags

The same three files are also linked into workspace/videos/ under a readable name taken from
the video's title (e.g. videos/when-hanuman-fought-lord-shiva.mp4), so finished videos are easy
to find without knowing the project slug.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from katha.ai import prompts
from katha.media import ffmpeg
from katha.media.subtitles import write_srt
from katha.models import Screenplay, YouTubeMetadata
from katha.pipeline import media
from katha.pipeline.context import Context
from katha.store import slugify

log = logging.getLogger(__name__)


def assemble(ctx: Context) -> None:
    project, s = ctx.project, ctx.settings
    screenplay = project.screenplay
    if not screenplay:
        raise RuntimeError("Run `katha plan` first.")
    shots = screenplay.all_shots()
    not_rendered = [shot.id for _, shot in shots if not ctx.has(shot.clip)]
    if not_rendered:
        raise RuntimeError(
            f"{len(not_rendered)} shots are not rendered yet (e.g. "
            f"{not_rendered[:3]}). Run `katha render` first."
        )

    out = ctx.dir / "output"
    final = out / "final.mp4"
    if final.exists():  # a resumed run: keep the finished video (delete it to rebuild)
        log.info("Keeping existing %s", final)
    else:
        joined = out / "joined.mp4"
        clips = [ctx.path(shot.clip) for _, shot in shots if shot.clip]
        log.info("Joining %d clips", len(clips))
        ffmpeg.concat(clips, joined, out / "concat.txt")
        (out / "concat.txt").unlink(missing_ok=True)

        music = ctx.path(project.music) if ctx.has(project.music) else None
        log.info("Mastering%s", " with music" if music else "")
        partial = out / "final.part.mp4"  # renamed only when complete, so a stop never leaves half a video
        ffmpeg.master(
            joined,
            partial,
            music=music,
            music_volume_db=s.music_volume_db,
            loudness_lufs=s.loudness_lufs,
        )
        partial.replace(final)
        joined.unlink(missing_ok=True)

    # Exact timings: every clip is as long as its file.
    segments, chapters, cursor = [], [], 0.0
    current_scene = None
    for scene, shot in shots:
        length = ffmpeg.duration(ctx.path(shot.clip))  # type: ignore[arg-type]
        if scene.id != current_scene:
            chapters.append((cursor, scene.title))
            current_scene = scene.id
        if shot.narration.strip():
            spoken = shot.audio_seconds or length
            segments.append((shot.narration, cursor, cursor + min(spoken, length)))
        cursor += length
    write_srt(segments, out / "final.srt")
    _write_metadata(ctx, screenplay, chapters)
    named = export_named(ctx)
    log.info("Done: %s", named or out / "final.mp4")


def _write_metadata(ctx: Context, screenplay: Screenplay, chapters: list[tuple[float, str]]) -> None:
    project = ctx.project
    out = ctx.dir / "output"
    if not project.metadata:
        project.metadata = ctx.ai.generate_json(
            prompts.METADATA.format(
                language=project.language,
                avoid_title=project.reference_title or "none",
                logline=screenplay.logline,
                characters=", ".join(f"{c.name} ({c.role})" for c in screenplay.characters),
                scenes="; ".join(s.title for s in screenplay.scenes),
            ),
            YouTubeMetadata,
        )
        ctx.save()
    meta = project.metadata
    description = meta.description
    if len(chapters) >= 3:  # YouTube needs 3+ chapters, the first at 0:00
        description += "\n\n" + "\n".join(f"{_clock(t)} {title}" for t, title in chapters)
    credit_lines = media.credits(ctx)
    if credit_lines:  # required by the CC licences of the photos and clips used
        description += "\n\nPhoto and video credits:\n" + "\n".join(credit_lines)
    (out / "metadata.json").write_text(
        json.dumps(
            {"title": meta.title, "description": description, "tags": meta.tags}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def readable_name(ctx: Context) -> str:
    """File name for the finished video, from its title. Titles look like "हिंदी शीर्षक | English
    title"; the English half gives a name that is easy to type, the Hindi half is dropped."""
    project = ctx.project
    title = project.metadata.title if project.metadata else project.title
    for part in reversed(title.split("|")):
        name = slugify(part.replace("'", "").replace("\u2019", ""))[:60].strip("-")
        if name != "project":
            return name
    return project.slug


def export_named(ctx: Context) -> Path | None:
    """Link output/final.{mp4,srt} and metadata.json into workspace/videos/<readable-name>.*.
    Hard links take no extra disk space and stay in sync; a copy is made if linking fails.
    Returns the video's readable path, or None if the video isn't finished."""
    out = ctx.dir / "output"
    final = out / "final.mp4"
    if not final.exists():
        return None
    videos = ctx.store.root / "videos"
    videos.mkdir(exist_ok=True)
    name = readable_name(ctx)
    taken = videos / f"{name}.mp4"
    if taken.exists() and not taken.samefile(final) and _owned_by_other(ctx, taken):
        name = f"{name}-{ctx.project.slug}"  # another video already has this title
    for source, suffix in ((final, ".mp4"), (out / "final.srt", ".srt"), (out / "metadata.json", ".json")):
        if not source.exists():
            continue
        target = videos / f"{name}{suffix}"
        if target.exists() and target.samefile(source):
            continue
        target.unlink(missing_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    return videos / f"{name}.mp4"


def _owned_by_other(ctx: Context, file: Path) -> bool:
    """True if `file` is another project's finished video (not a stale link to this project's
    previous render, which a rebuild leaves behind)."""
    for other in ctx.store.root.glob("*/output/final.mp4"):
        if other.parent.parent.name != ctx.project.slug and other.samefile(file):
            return True
    return False


def _clock(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
