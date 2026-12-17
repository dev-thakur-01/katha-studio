"""Stage 3: per-shot narration, keyframe and clip.

Order inside a shot matters: the narration is generated first because its length decides how
long the clip runs, so picture and voice always line up.

Consistency comes from reuse:
- voice: each speaker always uses the same voice and delivery instruction;
- characters: each keyframe is drawn with the character sheets of everyone in the frame;
- places: the location plate is attached to every shot set there;
- look: one fixed style guide on every prompt;
- cost: shots with `new_image: false` reuse the previous picture with a different camera move;
- real media: a shot with `media` (a photo or clip from media/, see pipeline/media.py) uses it
  instead of a drawn picture. Shots after it that share the picture continue a clip where the
  previous shot stopped.
"""

from __future__ import annotations

import logging
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from katha.ai import prompts
from katha.ai.gemini import GenerationError
from katha.media import ffmpeg
from katha.models import NARRATOR, Scene, Shot, VoiceProfile
from katha.pipeline.cast import location_plate
from katha.pipeline.context import Context
from katha.voices import for_provider

log = logging.getLogger(__name__)

MAX_REFERENCES = 6  # character sheets + location plate


def render(ctx: Context, redo: set[str] | None = None) -> None:
    """Render every shot that is missing an artifact. `redo` holds shot ids to render again."""
    screenplay = ctx.project.screenplay
    if not screenplay:
        raise RuntimeError("Run `katha plan` first.")
    missing = [c.name for c in screenplay.characters if not ctx.has(c.reference_image)]
    if ctx.photos_only:
        missing = []
        unmatched = [s.id for _, s in screenplay.all_shots() if s.new_image and not s.media]
        if unmatched:
            raise RuntimeError(
                f"{len(unmatched)} pictures have no photo (e.g. {unmatched[:3]}). Run `katha media`."
            )
    if missing:
        raise RuntimeError(f"Missing character sheets for {missing}. Run `katha cast` first.")
    ffmpeg.require_ffmpeg()

    redo = redo or set()
    for _, shot in screenplay.all_shots():
        if shot.id in redo:
            shot.image = shot.audio = shot.clip = None
            shot.audio_seconds = None
            ctx.path(_drawn(shot)).unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, ctx.settings.workers)) as pool:
        # Scenes are independent; shots inside a scene run in order (previous-shot reference).
        for future in [pool.submit(_render_scene, ctx, scene) for scene in screenplay.scenes]:
            future.result()


def revoice(ctx: Context, speed: float) -> int:
    """Set the narrator's speaking rate to `speed` (character voices keep their rate relative to
    it), drop every voice line and clip, and the finished video. Pictures are kept, so the next
    render only re-voices and rebuilds clips (free with Kokoro). Returns the lines to re-voice."""
    project = ctx.project
    assert project.narrator and project.screenplay
    ratio = speed / (project.narrator.speed or 1.0)
    project.narrator.speed = speed
    for character in project.screenplay.characters:
        if character.voice:
            character.voice.speed = round(character.voice.speed * ratio, 3)
    count = 0
    for _, shot in project.screenplay.all_shots():
        if shot.audio:
            ctx.path(shot.audio).unlink(missing_ok=True)
            count += 1
        if shot.clip:
            ctx.path(shot.clip).unlink(missing_ok=True)
        shot.audio = shot.clip = None
        shot.audio_seconds = None
    (ctx.dir / "output" / "final.mp4").unlink(missing_ok=True)
    ctx.save()
    return count


def _render_scene(ctx: Context, scene: Scene) -> None:
    previous: Shot | None = None
    for shot in scene.shots:
        _voice(ctx, shot)
        if not shot.new_image and previous and previous.image:
            _continue(ctx, previous, shot)  # reuse: no generation, a different camera move
        elif shot.media:
            _use_media(ctx, shot)
        else:
            _keyframe(ctx, scene, shot)
        _clip(ctx, shot)
        previous = shot


def _set_picture(ctx: Context, shot: Shot, image: str, media: str | None, start: float = 0.0) -> None:
    """Point a shot at its picture; the clip is rebuilt only if something changed."""
    if (shot.image, shot.media, shot.media_start) != (image, media, start):
        shot.image, shot.media, shot.media_start, shot.clip = image, media, start, None
        ctx.save()


def _continue(ctx: Context, previous: Shot, shot: Shot) -> None:
    assert previous.image
    start = 0.0
    if previous.media and _is_video(previous.media):  # carry on where the previous shot stopped
        start = previous.media_start + _seconds(ctx, previous)
        if start >= ffmpeg.duration(ctx.path(previous.media)) - 1.0:
            start = 0.0
    _set_picture(ctx, shot, previous.image, previous.media, start)


def _use_media(ctx: Context, shot: Shot) -> None:
    assert shot.media
    image = shot.media
    if _is_video(shot.media):  # a still from the clip stands in for it (thumbnail, reuse checks)
        image = f"shots/{shot.id}.media.jpg"
        if not ctx.has(image):
            source, still = ctx.path(shot.media), ctx.path(image)
            ffmpeg.run(["-ss", "0.5", "-i", str(source), "-frames:v", "1", str(still)])
    _set_picture(ctx, shot, image, shot.media, shot.media_start)


def _is_video(file: str) -> bool:
    return Path(file).suffix.lower() in {".mp4", ".mov", ".m4v", ".webm"}


def _drawn(shot: Shot) -> str:
    return f"shots/{shot.id}.png"


# ---- voice -----------------------------------------------------------------------------------


def _voice_for(ctx: Context, shot: Shot) -> VoiceProfile:
    narrator = ctx.project.narrator
    assert narrator and ctx.project.screenplay
    if shot.speaker == NARRATOR:
        return narrator
    character = ctx.project.screenplay.character(shot.speaker)
    return character.voice if character and character.voice else narrator


def _voice_for_provider(ctx: Context, shot: Shot) -> VoiceProfile:
    return for_provider(_voice_for(ctx, shot), ctx.project.voice_provider)


def _voice(ctx: Context, shot: Shot) -> None:
    if not shot.narration.strip() or ctx.has(shot.audio):
        return
    voice = _voice_for_provider(ctx, shot)
    log.info("Voice %s (%s, %s)", shot.id, ctx.project.voice_provider, voice.voice_name)
    wav = ctx.speech.synthesize_speech(
        shot.narration,
        voice_name=voice.voice_name,
        style=voice.style,
        language=ctx.project.language,
        speed=voice.speed,
    )
    relative = f"audio/{shot.id}.wav"
    path = ctx.path(relative)
    path.write_bytes(wav)
    if ctx.settings.voice_polish:
        ffmpeg.polish_voice(path)
    shot.audio, shot.audio_seconds = relative, _wav_seconds(path)
    shot.clip = None  # clip length depends on the audio
    ctx.save()


def _wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


# ---- keyframe --------------------------------------------------------------------------------


def _keyframe(ctx: Context, scene: Scene, shot: Shot) -> None:
    if ctx.has(_drawn(shot)):  # drawn before (also after real media is unassigned): never redraw
        _set_picture(ctx, shot, _drawn(shot), None)
        return
    project = ctx.project
    screenplay, style = project.screenplay, project.style
    assert screenplay and style
    cast = [c for cid in shot.characters if (c := screenplay.character(cid))]

    references: list[tuple[str, Path]] = []
    local = project.image_provider == "local"
    for character in cast:
        assert character.reference_image  # checked in render()
        if local:  # the local edit model copies every view on a sheet: give it one person
            references.append((f"{character.name} (full-body reference)", _front_view(ctx, character)))
        else:
            references.append((f"{character.name} (character sheet)", ctx.path(character.reference_image)))
    plate = location_plate(ctx, scene.location_id)
    if local and not ctx.settings.local_location_reference:
        plate = None
    if plate and len(references) < MAX_REFERENCES:
        references.append(("the location", ctx.path(plate)))
    if len(cast) > MAX_REFERENCES:
        log.warning(
            "Shot %s has %d characters; only %d sheets can be attached", shot.id, len(cast), MAX_REFERENCES
        )
        references = references[:MAX_REFERENCES]

    prompt = prompts.shot_image(
        shot, scene, screenplay.location(scene.location_id), cast, style, has_location_ref=bool(plate)
    )
    log.info("Keyframe %s", shot.id)
    image = ctx.images.generate_image(prompt, references=references, aspect_ratio="16:9")
    ctx.path(_drawn(shot)).write_bytes(image)
    _set_picture(ctx, shot, _drawn(shot), None)


def _front_view(ctx: Context, character) -> Path:
    """The front full-body view cut from a character sheet (views run left to right: portrait,
    front, side, back), so a reference shows one person once. Made once and cached."""
    from PIL import Image

    sheet = ctx.path(character.reference_image)
    front = sheet.with_name(f"{sheet.stem}.front.png")
    if not front.exists() or front.stat().st_mtime < sheet.stat().st_mtime:
        with Image.open(sheet) as image:
            w, h = image.size
            image.crop((int(w * 0.24), 0, int(w * 0.51), h)).save(front)
    return front


# ---- clip ------------------------------------------------------------------------------------


def _seconds(ctx: Context, shot: Shot) -> float:
    s = ctx.settings
    return (shot.audio_seconds + s.shot_tail_seconds) if shot.audio_seconds else s.silent_shot_seconds


def _clip(ctx: Context, shot: Shot) -> None:
    if ctx.has(shot.clip):
        return
    s = ctx.settings
    assert shot.image
    seconds = _seconds(ctx, shot)
    audio = ctx.path(shot.audio) if shot.audio else None
    relative = f"clips/{shot.id}.mp4"
    out = ctx.path(relative)

    if shot.media and _is_video(shot.media):
        ffmpeg.video_to_clip(
            ctx.path(shot.media),
            audio,
            out,
            seconds=seconds,
            width=s.width,
            height=s.height,
            fps=s.fps,
            start=shot.media_start,
        )
    elif shot.hero and not shot.media and _reserve_ai_video(ctx, shot):
        try:
            _ai_video_clip(ctx, shot, audio, out, seconds)
        except GenerationError as exc:
            log.warning("AI video failed for %s (%s); using pan/zoom instead", shot.id, exc)
            _still_clip(ctx, shot, audio, out, seconds)
    else:
        _still_clip(ctx, shot, audio, out, seconds)
    shot.clip = relative
    ctx.save()


def _still_clip(ctx: Context, shot: Shot, audio: Path | None, out: Path, seconds: float) -> None:
    s = ctx.settings
    assert shot.image
    ffmpeg.still_to_clip(
        ctx.path(shot.image),
        audio,
        out,
        seconds=seconds,
        motion=shot.motion,
        width=s.width,
        height=s.height,
        fps=s.fps,
    )


def _ai_raw_path(ctx: Context, shot: Shot) -> Path:
    return ctx.path(f"clips/{shot.id}.ai.mp4")


def _reserve_ai_video(ctx: Context, shot: Shot) -> bool:
    """True if this shot may use AI video: it already has a paid-for clip, or the budget allows
    one more (counted under the lock so parallel scenes can't overspend)."""
    if _ai_raw_path(ctx, shot).exists():
        return True
    with ctx.lock:
        if ctx.project.ai_video_shots_used >= ctx.settings.max_ai_video_shots:
            return False
        ctx.project.ai_video_shots_used += 1
        return True


def _ai_video_clip(ctx: Context, shot: Shot, audio: Path | None, out: Path, seconds: float) -> None:
    s, project = ctx.settings, ctx.project
    assert shot.image and project.screenplay and project.style
    cast = [c for cid in shot.characters if (c := project.screenplay.character(cid))]
    raw = _ai_raw_path(ctx, shot)
    if not raw.exists():  # an AI clip already paid for is never regenerated
        log.info("AI video %s (%d/%d)", shot.id, project.ai_video_shots_used, s.max_ai_video_shots)
        data = ctx.ai.generate_video(
            prompts.shot_motion(shot, cast),
            first_frame=ctx.path(shot.image),
            duration_seconds=8,
            negative_prompt=project.style.negative_prompt,
        )
        raw.write_bytes(data)
        ctx.save()
    ffmpeg.video_to_clip(raw, audio, out, seconds=seconds, width=s.width, height=s.height, fps=s.fps)
