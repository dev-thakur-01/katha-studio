"""Real photos and video clips instead of generated pictures.

workspace/<slug>/media/
  library.json   every item: file, kind, source, author, licence, what it shows
  *.jpg / *.mp4  the files: downloaded from Wikimedia Commons, or dropped in by you

Flow (`katha media <slug>`):
1. fetch: search Wikimedia Commons and keep only files whose licence allows reuse with credit
   (CC0, CC BY, CC BY-SA, public domain, GODL-India);
2. scan: add any file you put in media/ yourself (your own or licensed footage);
3. describe: Gemini looks at a small copy of each item once and says what it shows, and whether
   it fits the video at all (search results include off-topic files);
4. match: Gemini picks the best item for each picture in the plan, or none. Shots without a
   match keep their drawn picture.

Credits for every item used are added to the video description on `assemble`.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import logging
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Literal

from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from katha.pipeline.context import Context

log = logging.getLogger(__name__)

LIBRARY = "media/library.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm"}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "katha-studio/0.1 (local video tool)"
# Licences that allow reuse in a monetised video with a credit line.
ALLOWED_LICENCE = re.compile(r"^(cc0|cc[ -]by(-sa)?([ -][\d.]+)?|public domain|pd\b|godl)", re.IGNORECASE)
# Wikimedia asks automated clients to go slowly: one request at a time, a pause between files,
# and back off when told to (HTTP 429). 1920 px is one of its standard thumbnail widths.
REQUEST_PAUSE_SECONDS = 3.0
MAX_ATTEMPTS = 4
MAX_WAIT_SECONDS = 15 * 60  # Wikimedia often asks for 10 min; wait it out (fine in background runs)


class RateLimited(RuntimeError):
    """Wikimedia asked for a long pause; honour it by stopping, not by retrying sooner."""


DESCRIBE_BATCH = 8
MAX_USES = 2


class MediaItem(BaseModel):
    id: str
    file: str  # relative to the project folder
    kind: Literal["image", "video"]
    title: str = ""
    source_url: str = ""
    author: str = ""
    licence: str = ""
    licence_url: str = ""
    seconds: float | None = None  # videos only
    description: str = ""  # filled by describe()
    relevant: bool = True

    def credit(self) -> str:
        parts = [self.title or Path(self.file).name]
        if self.author:
            parts.append(f"by {self.author}")
        if self.licence:
            parts.append(self.licence)
        if self.source_url:
            parts.append(self.source_url)
        return " | ".join(parts)


class Library(BaseModel):
    items: list[MediaItem] = Field(default_factory=list)

    def get(self, file: str) -> MediaItem | None:
        return next((i for i in self.items if i.file == file), None)


def load_library(ctx: Context) -> Library:
    path = ctx.path(LIBRARY)
    return Library.model_validate_json(path.read_text("utf-8")) if path.exists() else Library()


def save_library(ctx: Context, library: Library) -> None:
    path = ctx.path(LIBRARY)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(library.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(path)


# ---- 1. fetch from Wikimedia Commons ---------------------------------------------------------


class SearchQueries(BaseModel):
    queries: list[str] = Field(description="Short English Wikimedia Commons search queries.")


def suggest_queries(ctx: Context, count: int = 14) -> list[str]:
    screenplay = ctx.project.screenplay
    assert screenplay
    prompt = (
        f"This video is: {screenplay.logline}\n"
        f"People: {', '.join(c.name for c in screenplay.characters)}\n"
        f"Places: {', '.join(loc.name for loc in screenplay.locations)}\n"
        f"Scenes: {'; '.join(s.title for s in screenplay.scenes)}\n\n"
        f"Write {count} short English search queries for Wikimedia Commons that find real photos "
        "to illustrate it: the real people by full name, the real venues, and general scenes "
        "(crowds, equipment, the sport, the era). Names in English, 1-4 words each, no years."
    )
    return ctx.ai.generate_json(prompt, SearchQueries).queries[:count]


def _polite_get(url: str, timeout: int) -> bytes:
    """GET with a pause before every request and a growing wait whenever Wikimedia says 429."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(REQUEST_PAUSE_SECONDS)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            wait = float(exc.headers.get("Retry-After") or 0) or 10 * 2**attempt
            wait = max(wait, 5.0)
            if wait > MAX_WAIT_SECONDS or attempt == MAX_ATTEMPTS - 1:
                raise RateLimited(f"Wikimedia asked to pause for {wait / 60:.0f} min") from exc
            log.info("Wikimedia asked to slow down; waiting %.0f s as it asks", wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _get_json(params: dict) -> dict:
    return json.loads(_polite_get(f"{COMMONS_API}?{urllib.parse.urlencode(params)}", timeout=30))


def _plain(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value or "")).strip()


def fetch_commons(ctx: Context, queries: list[str], per_query: int = 10, min_width: int = 1000) -> int:
    """Download reusable photos for each query. Returns how many new files were added."""
    library = load_library(ctx)
    known = {i.source_url for i in library.items}
    added = 0
    for query in queries:
        try:
            added += _fetch_query(ctx, library, known, query, per_query, min_width)
        except RateLimited as exc:
            log.warning("%s. Continuing with the files already downloaded; run again later for more.", exc)
            break
        finally:
            save_library(ctx, library)
    return added


def _fetch_query(
    ctx: Context, library: Library, known: set[str], query: str, per_query: int, min_width: int
) -> int:
    data = _get_json(
        {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": per_query,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "iiurlwidth": 1920,
        }
    )
    kept = 0
    for page in (data.get("query", {}).get("pages") or {}).values():
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        licence = _plain(meta.get("LicenseShortName", {}).get("value", ""))
        page_url = info.get("descriptionurl", "")
        if info.get("width", 0) < min_width or not ALLOWED_LICENCE.match(licence) or page_url in known:
            continue
        item_id = "commons_" + hashlib.sha1(page_url.encode()).hexdigest()[:10]
        relative = f"media/{item_id}.jpg"
        try:
            _cached_download(ctx, info.get("thumburl") or info["url"], item_id, ctx.path(relative))
        except RateLimited:
            raise
        except Exception as exc:  # one broken file must not stop the rest
            log.warning("Skipping %s: %s", page["title"], exc)
            continue
        library.items.append(
            MediaItem(
                id=item_id,
                file=relative,
                kind="image",
                title=page["title"].removeprefix("File:"),
                source_url=page_url,
                author=_plain(meta.get("Artist", {}).get("value", "")),
                licence=licence,
                licence_url=meta.get("LicenseUrl", {}).get("value", ""),
            )
        )
        known.add(page_url)
        kept += 1
    log.info("Commons '%s': %d new", query, kept)
    return kept


def _cache_dir(ctx: Context) -> Path:
    """Commons files are shared by every project, so a photo is downloaded once."""
    return ctx.settings.models_dir.parent / "commons"


def _cached_download(ctx: Context, url: str, item_id: str, target: Path) -> None:
    cached = _cache_dir(ctx) / f"{item_id}.jpg"
    if not cached.exists():
        _download_jpeg(url, cached)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, target)


def import_from(ctx: Context, other: Context) -> int:
    """Copy another project's library (files and credits). Items are judged again for this video."""
    library, theirs = load_library(ctx), load_library(other)
    known = {i.file for i in library.items}
    added = 0
    for item in theirs.items:
        if item.file in known or not other.path(item.file).exists():
            continue
        ctx.path(item.file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(other.path(item.file), ctx.path(item.file))
        # keep what it shows, but decide again whether it fits this video
        library.items.append(item.model_copy(update={"description": "", "relevant": True}))
        added += 1
    save_library(ctx, library)
    return added


def _download_jpeg(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(io.BytesIO(_polite_get(url, timeout=60))).convert("RGB")
    image.save(target, "JPEG", quality=92)


# ---- 2. files you add yourself ---------------------------------------------------------------


def scan_folder(ctx: Context) -> int:
    """Add files dropped into media/ by hand. Their credit is yours to fill in library.json."""
    library = load_library(ctx)
    folder = ctx.path("media")
    folder.mkdir(parents=True, exist_ok=True)
    added = 0
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        relative = f"media/{path.name}"
        if suffix not in IMAGE_SUFFIXES | VIDEO_SUFFIXES or library.get(relative):
            continue
        kind: Literal["image", "video"] = "video" if suffix in VIDEO_SUFFIXES else "image"
        library.items.append(
            MediaItem(
                id=re.sub(r"\W+", "_", path.stem).lower(),
                file=relative,
                kind=kind,
                title=path.stem,
                licence="own or licensed",
                seconds=_video_seconds(path) if kind == "video" else None,
            )
        )
        added += 1
    save_library(ctx, library)
    return added


def _video_seconds(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


# ---- 3. describe -----------------------------------------------------------------------------


class Description(BaseModel):
    index: int
    shows: str = Field(description="What is visible: who/what, action, setting, in one sentence.")
    relevant: bool = Field(description="Does it fit the video (see the rules)?")


class Descriptions(BaseModel):
    items: list[Description]


def describe(ctx: Context) -> int:
    """Let Gemini look at every item not described yet (a small copy, in batches)."""
    library = load_library(ctx)
    todo = [i for i in library.items if not i.description]
    screenplay = ctx.project.screenplay
    assert screenplay
    for start in range(0, len(todo), DESCRIBE_BATCH):
        batch = todo[start : start + DESCRIBE_BATCH]
        parts = [types.Part.from_bytes(data=_preview(ctx, item), mime_type="image/jpeg") for item in batch]
        names = "\n".join(f"Image {n}: file title '{item.title}'" for n, item in enumerate(batch))
        prompt = (
            f"These {len(batch)} images are numbered 0-{len(batch) - 1} in order.\n{names}\n\n"
            f"The video is about: {screenplay.logline}\n"
            "For each image say what it shows (name a famous person only if the file title names "
            "them) and whether it fits this video. It fits if it shows a person the video is "
            "about, a place in it, or its subject (e.g. the sport) in action, from any year. It "
            "does not fit if it is unrelated (another person or subject that only shares a name) "
            "or an off-topic occasion (award ceremony, politics, family, red carpet) the video "
            "does not mention."
        )
        result = ctx.ai.generate_json(prompt, Descriptions, extra_parts=parts, temperature=0.2)
        for d in result.items:
            if 0 <= d.index < len(batch):
                batch[d.index].description, batch[d.index].relevant = d.shows, d.relevant
        save_library(ctx, library)
        log.info("Described %d/%d", min(start + DESCRIBE_BATCH, len(todo)), len(todo))
    return len(todo)


def _preview(ctx: Context, item: MediaItem) -> bytes:
    path = ctx.path(item.file)
    if item.kind == "video":  # one frame from the middle
        frame = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{(item.seconds or 2) / 2:.2f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        image = Image.open(io.BytesIO(frame))
    else:
        image = Image.open(path)
    image = image.convert("RGB")
    image.thumbnail((512, 512))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


# ---- 4. match --------------------------------------------------------------------------------


class Assignment(BaseModel):
    shot_id: str
    media_id: str = Field(description="Id of the best item, or empty if nothing fits.")


class Assignments(BaseModel):
    assignments: list[Assignment]


def match(ctx: Context, max_uses: int = MAX_USES) -> int:
    """Give each picture in the plan the best real item, or none. Returns pictures matched."""
    screenplay = ctx.project.screenplay
    assert screenplay
    library = load_library(ctx)
    usable = {i.id: i for i in library.items if i.relevant and i.description}
    if not usable:
        log.warning("No usable media; run fetch/scan and describe first")
        return 0
    usable = _prefer_fresh(ctx, usable)

    groups: list[tuple[str, str, str]] = []  # (shot id, narration of the picture, visual prompt)
    for scene in screenplay.scenes:
        for i, shot in enumerate(scene.shots):
            if shot.new_image or i == 0:
                groups.append((shot.id, shot.narration, shot.visual_prompt))
            elif groups:
                sid, words, visual = groups[-1]
                groups[-1] = (sid, f"{words} {shot.narration}", visual)

    fill_all = ctx.photos_only
    if fill_all:  # every picture needs a photo: allow enough reuse to cover them all
        max_uses = max(max_uses, -(-len(groups) // len(usable)) + 1)
    pictures = "\n".join(f'- {sid}: says "{words[:300]}" | shows: {visual}' for sid, words, visual in groups)
    catalogue = "\n".join(f"- {i.id} ({i.kind}): {i.description}" for i in usable.values())
    prompt = (
        "Pick a real photo or clip for each picture of a narrated video.\n\n"
        f"PICTURES (id: narration | intended visual):\n{pictures}\n\n"
        f"MEDIA:\n{catalogue}\n\n"
        "Rules:\n"
        + (
            "- Every picture needs an item: choose the closest fit (the person named, the place, "
            "the kind of action, or else a general scene of the venue or crowd).\n"
            if fill_all
            else "- Choose an item only if it fits what the narration says at that moment: the "
            "person named, the place, or the kind of action. Otherwise leave media_id empty.\n"
        )
        + "- Items may be from a different year (a venue, a player portrait); that is fine, but "
        "never a different sport, the wrong person, or a mood that contradicts the line.\n"
        f"- Use each item at most {max_uses} times, and never twice in a row.\n"
        "- Return one entry per picture id."
    )
    result = ctx.ai.generate_json(prompt, Assignments, temperature=0.2)

    chosen = {a.shot_id: a.media_id for a in result.assignments if a.media_id in usable}
    uses: dict[str, int] = {}
    matched = 0
    fallback = next(iter(usable))  # photos-only: a picture left empty repeats the last photo
    for scene in screenplay.scenes:
        for shot in scene.shots:
            if not (shot.new_image or shot is scene.shots[0]):
                continue
            media_id = chosen.get(shot.id)
            if fill_all and not (media_id and uses.get(media_id, 0) < max_uses):
                media_id = fallback
            if fill_all:
                fallback = media_id or fallback
                uses[media_id] = uses.get(media_id, 0) + 1
                file = usable[media_id].file
                matched += 1
            elif media_id and uses.get(media_id, 0) < max_uses:
                uses[media_id] = uses.get(media_id, 0) + 1
                file = usable[media_id].file
                matched += 1
            else:
                file = None
            if shot.media != file:
                shot.media, shot.media_start, shot.clip = file, 0.0, None
    ctx.save()
    log.info("Matched %d of %d pictures with real media", matched, len(groups))
    return matched


def used_elsewhere(ctx: Context) -> set[str]:
    """Sources (Commons page URLs) of the media shown in the workspace's other projects."""
    used: set[str] = set()
    for project_file in ctx.dir.parent.glob("*/project.json"):
        other = project_file.parent
        if other == ctx.dir or not (other / LIBRARY).exists():
            continue
        try:
            sources = {
                i["file"]: i.get("source_url", "")
                for i in json.loads((other / LIBRARY).read_text("utf-8")).get("items", [])
            }
            screenplay = json.loads(project_file.read_text("utf-8")).get("screenplay") or {}
        except (OSError, ValueError):
            continue
        for scene in screenplay.get("scenes", []):
            for shot in scene.get("shots", []):
                if sources.get(shot.get("media") or ""):
                    used.add(sources[shot["media"]])
    return used


def _prefer_fresh(ctx: Context, usable: dict[str, MediaItem]) -> dict[str, MediaItem]:
    """Drop items already shown in another video, so videos on related topics don't repeat
    the same photos. Keeps them all if too few fresh ones would remain."""
    used = used_elsewhere(ctx)
    fresh = {k: i for k, i in usable.items() if not (i.source_url and i.source_url in used)}
    if len(fresh) == len(usable):
        return usable
    assert ctx.project.screenplay
    pictures = sum(s.new_image for _, s in ctx.project.screenplay.all_shots())
    needed = max(10, pictures // 4) if ctx.photos_only else 1
    if len(fresh) < needed:
        log.warning(
            "Only %d of %d photos are unused in other videos (need %d); allowing repeats",
            len(fresh), len(usable), needed,
        )
        return usable
    log.info("Skipping %d photos already used in other videos; %d fresh", len(usable) - len(fresh), len(fresh))
    return fresh


def credits(ctx: Context) -> list[str]:
    """Credit lines for every library item used in the plan, in order of first use."""
    screenplay = ctx.project.screenplay
    if not screenplay:
        return []
    library = load_library(ctx)
    used: list[str] = []
    for _, shot in screenplay.all_shots():
        if shot.media and shot.media not in used:
            used.append(shot.media)
    return [item.credit() for f in used if (item := library.get(f))]
