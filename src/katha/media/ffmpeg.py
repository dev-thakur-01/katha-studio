"""ffmpeg/ffprobe helpers. All video is produced at one resolution, frame rate, pixel format and
audio format, so the final join can stream-copy instead of re-encoding."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from katha.models import Motion

AUDIO_RATE = 48_000
VIDEO_CODEC = ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]
AUDIO_CODEC = ["-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), "-ac", "2"]


class FFmpegError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise FFmpegError(f"{tool} not found on PATH. Install it (macOS: brew install ffmpeg).")


def run(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FFmpegError(f"ffmpeg failed: {result.stderr.strip()[-2000:]}\ncmd: {' '.join(cmd)}")


def duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def _motion_filter(motion: Motion, frames: int, width: int, height: int, fps: int) -> str:
    """Slow pan/zoom over a still image. The image is first scaled up so the crop window can move
    without reaching the edges, and the zoom uses smooth per-frame steps to avoid jitter."""
    zoom_max = 1.15
    progress = f"(on/{max(frames - 1, 1)})"  # 0 -> 1 over the clip
    zoom = {
        Motion.PUSH_IN: f"1+{zoom_max - 1}*{progress}",
        Motion.PULL_OUT: f"{zoom_max}-{zoom_max - 1}*{progress}",
    }.get(motion, f"{zoom_max}")
    centre_x, centre_y = "(iw-iw/zoom)/2", "(ih-ih/zoom)/2"
    x, y = {
        Motion.PAN_LEFT: (f"(iw-iw/zoom)*(1-{progress})", centre_y),
        Motion.PAN_RIGHT: (f"(iw-iw/zoom)*{progress}", centre_y),
        Motion.PAN_UP: (centre_x, f"(ih-ih/zoom)*(1-{progress})"),
        Motion.PAN_DOWN: (centre_x, f"(ih-ih/zoom)*{progress}"),
    }.get(motion, (centre_x, centre_y))
    if motion == Motion.STATIC:
        zoom, x, y = "1", "0", "0"
    # Upscaling 4x before zoompan removes the stair-step jitter zoompan has on small inputs.
    return (
        f"scale={width * 4}:{height * 4}:force_original_aspect_ratio=increase,"
        f"crop={width * 4}:{height * 4},"
        f"zoompan=z='{zoom}':x='{x}':y='{y}':d={frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )


def still_to_clip(
    image: Path,
    audio: Path | None,
    out: Path,
    *,
    seconds: float,
    motion: Motion,
    width: int,
    height: int,
    fps: int,
) -> None:
    """Turn a still into a clip of exactly `seconds`, with the shot's narration (or silence)."""
    frames = max(1, round(seconds * fps))
    vf = _motion_filter(motion, frames, width, height, fps)
    # A single input frame: zoompan itself emits all `frames` output frames from it.
    inputs = ["-i", str(image)]
    inputs += _audio_input(audio)
    run(
        [
            *inputs,
            "-filter_complex",
            f"[0:v]{vf}[v];[1:a]{_audio_pad(seconds)}[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            f"{seconds:.3f}",
            *VIDEO_CODEC,
            *AUDIO_CODEC,
            str(out),
        ]
    )


def video_to_clip(
    video: Path,
    audio: Path | None,
    out: Path,
    *,
    seconds: float,
    width: int,
    height: int,
    fps: int,
    start: float = 0.0,
) -> None:
    """Fit a video (AI-generated or real footage, from `start`) to the shot length, slowing it
    down if too little is left, and replace its audio with the shot's narration."""
    source_seconds = max(0.1, duration(video) - start)
    stretch = max(1.0, seconds / source_seconds)
    vf = (
        f"setpts={stretch:.4f}*PTS,fps={fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
        f"format=yuv420p"
    )
    run(
        [
            "-ss",
            f"{start:.3f}",
            "-i",
            str(video),
            *_audio_input(audio),
            "-filter_complex",
            f"[0:v]{vf}[v];[1:a]{_audio_pad(seconds)}[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            f"{seconds:.3f}",
            *VIDEO_CODEC,
            *AUDIO_CODEC,
            str(out),
        ]
    )


def concat(clips: list[Path], out: Path, list_file: Path) -> None:
    """Join clips that share one encoding, without re-encoding."""
    list_file.write_text("".join(f"file '{c.resolve()}'\n" for c in clips), encoding="utf-8")
    run(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out)])


# Voice clean-up: cut rumble, dip boxiness, lift presence (3-4 kHz) and air, then compress so
# quiet syllables stay clear over the music bed. Length is unchanged.
VOICE_POLISH = (
    "highpass=f=80,"
    "equalizer=f=250:t=q:w=1:g=-2,"
    "equalizer=f=3500:t=q:w=1.2:g=4,"
    "equalizer=f=9000:t=h:w=1:g=2,"
    "acompressor=threshold=-20dB:ratio=3:attack=5:release=80:makeup=3,"
    "alimiter=limit=0.95"
)


def polish_voice(wav: Path) -> None:
    """Apply VOICE_POLISH to a narration WAV in place."""
    tmp = wav.with_suffix(".polish.wav")
    run(["-i", str(wav), "-af", VOICE_POLISH, str(tmp)])
    tmp.replace(wav)


def master(
    video: Path,
    out: Path,
    *,
    music: Path | None,
    music_volume_db: float,
    loudness_lufs: float,
    fade_seconds: float = 1.0,
) -> None:
    """Final mix: optional music bed ducked under the narration, fades in/out, and loudness
    normalisation so every video lands at the same level."""
    total = duration(video)
    fade_out_start = max(0.0, total - fade_seconds)
    video_fades = f"fade=t=in:st=0:d={fade_seconds},fade=t=out:st={fade_out_start:.3f}:d={fade_seconds}"
    loudnorm = f"loudnorm=I={loudness_lufs}:TP=-1.5:LRA=11"
    if music:
        audio_graph = (
            f"[1:a]aloop=loop=-1:size=2e9,atrim=0:{total:.3f},volume={music_volume_db}dB[bed];"
            f"[bed][0:a]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[ducked];"
            f"[0:a][ducked]amix=inputs=2:duration=first:normalize=0,{loudnorm},"
            f"afade=t=out:st={fade_out_start:.3f}:d={fade_seconds}[a]"
        )
        inputs = ["-i", str(video), "-i", str(music)]
    else:
        audio_graph = f"[0:a]{loudnorm},afade=t=out:st={fade_out_start:.3f}:d={fade_seconds}[a]"
        inputs = ["-i", str(video)]
    run(
        [
            *inputs,
            "-filter_complex",
            f"[0:v]{video_fades}[v];{audio_graph}",
            "-map",
            "[v]",
            "-map",
            "[a]",
            *VIDEO_CODEC,
            *AUDIO_CODEC,
            "-movflags",
            "+faststart",
            str(out),
        ]
    )


def _audio_input(audio: Path | None) -> list[str]:
    if audio:
        return ["-i", str(audio)]
    return ["-f", "lavfi", "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo"]


def _audio_pad(seconds: float) -> str:
    """Resample to the shared format and pad with silence up to the clip length."""
    return (
        f"aresample={AUDIO_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,apad=whole_dur={seconds:.3f}"
    )
