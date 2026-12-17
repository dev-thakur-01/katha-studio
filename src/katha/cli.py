"""Command-line entry point: `katha --help`."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Annotated

import typer

from katha import cost
from katha.config import ImageProviderName, VoiceProviderName, get_settings
from katha.models import Project
from katha.pipeline import cast as cast_stage
from katha.pipeline import media as media_stage
from katha.pipeline import plan as plan_stage
from katha.pipeline import publish, render
from katha.pipeline.context import Context
from katha.presets import PRESETS
from katha.store import ProjectStore, slugify
from katha.voices import switch_provider

app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Script -> narrated, illustrated YouTube video."
)

Slug = Annotated[str, typer.Argument(help="Project slug (see `katha list`).")]


def _ids(value: str | None) -> set[str]:
    return {v.strip() for v in value.split(",") if v.strip()} if value else set()


def _ctx(slug: str) -> Context:
    store = ProjectStore()
    return Context(project=store.load(slug), store=store)


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
    log_file: Annotated[Path | None, typer.Option(help="Also write the log to this file.")] = None,
) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    for noisy in ("httpx", "httpx2", "httpcore", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def new(
    title: Annotated[str, typer.Argument(help="Working title.")],
    script: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Your script (text file).")
    ] = None,
    topic: Annotated[
        str | None,
        typer.Option(help="No script? Describe the story and an original script is written for you."),
    ] = None,
    minutes: Annotated[float, typer.Option(help="Target length when writing from --topic.")] = 3.0,
    preset: Annotated[str, typer.Option(help=f"One of: {', '.join(PRESETS)}")] = "mythology",
    images: Annotated[
        ImageProviderName | None,
        typer.Option(help="gemini (paid, best consistency) or local (free, FLUX on this Mac)."),
    ] = None,
    voice: Annotated[
        VoiceProviderName | None, typer.Option(help="kokoro (free, on this Mac) or gemini (paid).")
    ] = None,
    reference: Annotated[str | None, typer.Option(help="YouTube URL to borrow STYLE from.")] = None,
    language: Annotated[str, typer.Option(help="Narration language (BCP-47).")] = "hi-IN",
    music: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Royalty-free music bed.")
    ] = None,
    slug: Annotated[str | None, typer.Option(help="Folder name; derived from title if omitted.")] = None,
) -> None:
    """Create a project from a script file, or from a topic (the script is written for you)."""
    if preset not in PRESETS:
        raise typer.BadParameter(f"Unknown preset; choose one of {', '.join(PRESETS)}")
    if bool(script) == bool(topic):
        raise typer.BadParameter("Give exactly one of --script or --topic.")
    settings = get_settings()
    store = ProjectStore()
    project = Project(
        slug=slug or slugify(title),
        title=title,
        language=language,
        source_script=script.read_text(encoding="utf-8").strip() if script else "",
        reference_url=reference,
        style_preset=preset,
        image_provider=images or settings.image_provider,
        voice_provider=voice or settings.voice_provider,
    )
    store.create(project)
    if topic:
        typer.echo("Writing an original script...")
        project.source_script = plan_stage.write_script(Context(project=project, store=store), topic, minutes)
    (store.dir(project.slug) / "script.txt").write_text(project.source_script + "\n", encoding="utf-8")
    if music:
        target = store.dir(project.slug) / f"music{music.suffix.lower()}"
        shutil.copyfile(music, target)
        project.music = target.name
    store.save(project)
    typer.echo(
        f"Created {store.dir(project.slug)} (images: {project.image_provider}, "
        f"voice: {project.voice_provider})"
    )
    typer.echo(f"Read/edit {store.dir(project.slug) / 'script.txt'}, then: katha plan {project.slug}")


@app.command(name="set")
def set_cmd(
    slug: Slug,
    images: Annotated[
        ImageProviderName | None, typer.Option(help="gemini, local or photos (real photos only).")
    ] = None,
    voice: Annotated[VoiceProviderName | None, typer.Option(help="kokoro or gemini")] = None,
) -> None:
    """Switch a project's image or voice provider. Switching voice re-voices every shot on the
    next `render` (pictures are kept). Switching images affects only pictures not made yet;
    use `render --redo` to redraw specific shots."""
    ctx = _ctx(slug)
    if images:
        ctx.project.image_provider = images
    if voice and voice != ctx.project.voice_provider:
        switch_provider(ctx.project, voice)
        # Existing narration was made with the old voices: drop it so `render` re-voices every
        # shot (pictures are kept).
        for _, shot in ctx.project.screenplay.all_shots() if ctx.project.screenplay else []:
            shot.audio = shot.audio_seconds = shot.clip = None
    ctx.save()
    typer.echo(f"{slug}: images={ctx.project.image_provider}, voice={ctx.project.voice_provider}")


@app.command()
def plan(
    slug: Slug,
    rewrite: Annotated[
        bool, typer.Option(help="Rewrite the script as polished narration instead of keeping its wording.")
    ] = False,
) -> None:
    """Plan characters, locations, scenes and shots (cheap text calls only)."""
    ctx = _ctx(slug)
    screenplay = plan_stage.plan(ctx, rewrite=rewrite)
    typer.echo(plan_stage.summary(screenplay))
    typer.echo(f"\nEstimate: {cost.estimate(ctx.project, ctx.settings)}")
    typer.echo(f"Edit {ctx.dir / 'project.json'} if needed, then: katha cast {slug}")


@app.command()
def cast(
    slug: Slug,
    redo: Annotated[
        str | None, typer.Option(help="Comma-separated character/location ids to regenerate.")
    ] = None,
) -> None:
    """Generate character sheets and location plates. Review them before rendering."""
    ctx = _ctx(slug)
    cast_stage.build_cast(ctx, _ids(redo))
    typer.echo(f"Review {ctx.dir / 'characters'}, then: katha render {slug}")


@app.command(name="render")
def render_cmd(
    slug: Slug,
    redo: Annotated[
        str | None, typer.Option(help="Comma-separated shot ids to regenerate (image, voice and clip).")
    ] = None,
) -> None:
    """Generate narration, keyframes and clips for every shot not yet rendered."""
    ctx = _ctx(slug)
    render.render(ctx, _ids(redo))
    typer.echo(f"Rendered. Next: katha assemble {slug}")


@app.command()
def revoice(
    slug: Slug,
    speed: Annotated[float, typer.Option(help="Narrator speaking rate (Kokoro), e.g. 0.85.")],
) -> None:
    """Re-voice a project at a new speaking rate and rebuild its video. Pictures, script and
    title are kept, so with Kokoro this costs nothing."""
    ctx = _ctx(slug)
    lines = render.revoice(ctx, speed)
    logging.getLogger("katha").info("Re-voicing %d lines of %s at speed %s", lines, slug, speed)
    render.render(ctx)
    publish.assemble(ctx)
    typer.echo(f"Done: {publish.export_named(ctx)}")


@app.command()
def assemble(slug: Slug) -> None:
    """Join clips, master audio, write captions and metadata."""
    ctx = _ctx(slug)
    publish.assemble(ctx)
    typer.echo(f"Output in {ctx.dir / 'output'}")


@app.command()
def media(
    slug: Slug,
    query: Annotated[
        list[str] | None,
        typer.Option("--query", "-q", help="Wikimedia Commons search (repeatable). Default: suggested."),
    ] = None,
    fetch: Annotated[bool, typer.Option(help="Search Wikimedia Commons for reusable photos.")] = True,
    per_query: Annotated[int, typer.Option(help="Search results checked per query.")] = 10,
    max_uses: Annotated[int, typer.Option(help="Times one photo or clip may be used.")] = 2,
    from_project: Annotated[
        list[str] | None, typer.Option("--from", help="Also use the photos of these projects (repeatable).")
    ] = None,
) -> None:
    """Use real photos and clips instead of drawn pictures where they fit.

    Searches Wikimedia Commons (only licences that allow reuse with credit), adds files you put in
    workspace/<slug>/media/ yourself, lets Gemini see each one once, and matches them to the
    plan. Pictures without a match stay drawn. Then run `render` and `assemble`; credits go into
    the description automatically.
    """
    ctx = _ctx(slug)
    if not ctx.project.screenplay:
        raise typer.BadParameter("Run `katha plan` first.")
    for other in from_project or []:
        added = media_stage.import_from(ctx, _ctx(other))
        typer.echo(f"Imported {added} items from {other}")
    matched = _media_stage(ctx, query or None, fetch=fetch, per_query=per_query, max_uses=max_uses)
    typer.echo(f"{matched} pictures will use real media. Next: katha render {slug} && katha assemble {slug}")


def _media_stage(
    ctx: Context, queries: list[str] | None, *, fetch: bool = True, per_query: int = 10, max_uses: int = 2
) -> int:
    log = logging.getLogger("katha")
    if fetch:
        queries = queries or media_stage.suggest_queries(ctx)
        log.info("Searching Wikimedia Commons: %s", ", ".join(queries))
        media_stage.fetch_commons(ctx, queries, per_query=per_query)
    media_stage.scan_folder(ctx)
    media_stage.describe(ctx)
    library = media_stage.load_library(ctx)
    relevant = sum(i.relevant for i in library.items)
    log.info("Library: %d items, %d fit this video", len(library.items), relevant)
    assert ctx.project.screenplay
    pictures = sum(s.new_image for _, s in ctx.project.screenplay.all_shots())
    needed = max(10, pictures // 4) if ctx.photos_only else 1  # each photo at most ~4 times
    if relevant < needed:
        raise RuntimeError(
            f"Only {relevant} usable photos for {pictures} pictures (need {needed}). Add photos to "
            f"{ctx.dir / 'media'}, use `katha media --from <project>`, or run again later "
            "(Wikimedia may have paused downloads)."
        )
    return media_stage.match(ctx, max_uses=max_uses)


def _photos_needed(ctx: Context) -> bool:
    assert ctx.project.screenplay
    return ctx.photos_only and any(s.new_image and not s.media for _, s in ctx.project.screenplay.all_shots())


def _video_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{6,})", url)
    return match.group(1) if match else slugify(url)[-20:]


def _project_for(store: ProjectStore, url: str) -> str | None:
    """The project already made from this reference video, whatever its folder is called now."""
    video_id = _video_id(url)
    for slug in store.list():
        reference = store.load(slug).reference_url
        if reference and _video_id(reference) == video_id:
            return slug
    return None


def _readable_folder(ctx: Context) -> Context:
    """Rename a finished `ref-<id>` project folder to `<english-title>-<id>` (as in
    workspace/videos/), so it is easy to find. Unfinished projects keep `ref-<id>`."""
    project = ctx.project
    if not (project.slug.startswith("ref-") and project.reference_url):
        return ctx
    if not (ctx.dir / "output" / "final.mp4").exists():
        return ctx
    new_slug = f"{publish.readable_name(ctx)}-{_video_id(project.reference_url).lower()}"
    if new_slug == project.slug or ctx.store.dir(new_slug).exists():
        return ctx
    old = project.slug
    ctx.store.rename(project, new_slug)
    logging.getLogger("katha").info("Project folder renamed: %s -> %s", old, new_slug)
    return Context(project=project, store=ctx.store)


def _from_video(
    url: str,
    *,
    notes: str,
    minutes: float | None,
    images: str | None,
    voice: str | None,
    language: str,
    music: Path | None,
    slug: str | None,
) -> Context:
    """Create (or reopen) a project from a reference video and write its original script."""
    from katha.pipeline import reference

    settings = get_settings()
    store = ProjectStore()
    slug = slug or _project_for(store, url) or f"ref-{_video_id(url).lower()}"
    if (store.dir(slug) / "project.json").exists():
        logging.getLogger("katha").info("Project %s exists; resuming", slug)
        ctx = Context(project=store.load(slug), store=store)
        if ctx.project.source_script:
            return ctx
        project = ctx.project
    else:
        title = reference.reference_title(url) or slug
        project = Project(
            slug=slug,
            title=title,
            language=language,
            source_script="",
            reference_url=url,
            reference_title=title,
            notes=notes,
            image_provider=images or settings.image_provider,
            voice_provider=voice or settings.voice_provider,
        )
        store.create(project)
        ctx = Context(project=project, store=store)

    saved = ctx.dir / "reference" / "analysis.json"  # the video is watched (and paid for) once
    analysis = (
        reference.ReferenceAnalysis.model_validate_json(saved.read_text(encoding="utf-8"))
        if saved.exists()
        else reference.analyse(ctx, url)
    )
    project.style_preset = analysis.preset
    project.style = analysis.style
    ctx.save()
    project.source_script = reference.write_script(ctx, analysis, notes=project.notes, minutes=minutes)
    (ctx.dir / "script.txt").write_text(project.source_script + "\n", encoding="utf-8")
    if music:
        target = ctx.dir / f"music{music.suffix.lower()}"
        shutil.copyfile(music, target)
        project.music = target.name
    ctx.save()
    words = len(project.source_script.split())
    logging.getLogger("katha").info(
        "Script written: %d words (~%.0f min). Saved to %s",
        words,
        words / plan_stage.WORDS_PER_SECOND / 60,
        ctx.dir / "script.txt",
    )
    return ctx


VideoUrl = Annotated[
    str, typer.Argument(help="Reference YouTube URL (its story and style are used, not its words).")
]
Notes = Annotated[
    str, typer.Option(help='Your tweaks, e.g. "Narada narrates; end with a lesson for today\'s youth".')
]
Minutes = Annotated[float | None, typer.Option(help="Target length (default: same as the reference).")]
Images = Annotated[
    ImageProviderName | None,
    typer.Option(help="gemini (paid), local (free, drawn on this Mac) or photos (real photos only)."),
]
Voice = Annotated[VoiceProviderName | None, typer.Option(help="kokoro or gemini")]


@app.command(name="from-video")
def from_video(
    url: VideoUrl,
    notes: Notes = "",
    minutes: Minutes = None,
    images: Images = None,
    voice: Voice = None,
    language: str = "hi-IN",
    music: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    slug: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Reference video -> original script of the same story and length (review it, then plan)."""
    ctx = _from_video(
        url,
        notes=notes,
        minutes=minutes,
        images=images,
        voice=voice,
        language=language,
        music=music,
        slug=slug,
    )
    typer.echo(f"Read/edit {ctx.dir / 'script.txt'}, then: katha run {ctx.project.slug} --yes")


@app.command()
def make(
    url: VideoUrl,
    notes: Notes = "",
    minutes: Minutes = None,
    images: Images = None,
    voice: Voice = None,
    language: str = "hi-IN",
    music: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    slug: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Reference video -> finished video, unattended (for overnight runs). Re-running the same
    command resumes where it stopped and never redoes finished work."""
    log = logging.getLogger("katha")
    ctx = _from_video(
        url,
        notes=notes,
        minutes=minutes,
        images=images,
        voice=voice,
        language=language,
        music=music,
        slug=slug,
    )
    if not ctx.project.screenplay:
        plan_stage.plan(ctx)
    log.info("Estimate: %s", cost.estimate(ctx.project, ctx.settings))
    if _photos_needed(ctx):
        _media_stage(ctx, None)
    cast_stage.build_cast(ctx)
    for attempt in (1, 2):  # a second pass picks up any shot that failed transiently
        try:
            render.render(ctx)
            break
        except Exception:
            if attempt == 2:
                raise
            log.exception("Render failed; retrying once")
    publish.assemble(ctx)
    ctx = _readable_folder(ctx)
    log.info("DONE %s -> %s", ctx.project.slug, publish.export_named(ctx) or ctx.dir / "output" / "final.mp4")
    log.info("Usage: %s", cost.actual(ctx.ledger, ctx.settings))


@app.command()
def run(
    slug: Slug,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Don't ask for confirmation after the estimate.")
    ] = False,
) -> None:
    """Every stage in order, skipping work that is already done."""
    ctx = _ctx(slug)
    if not ctx.project.screenplay:
        plan_stage.plan(ctx)
    typer.echo(f"Estimate: {cost.estimate(ctx.project, ctx.settings)}")
    if not yes:
        typer.confirm("Continue with image, voice and video generation?", abort=True)
    if _photos_needed(ctx):
        _media_stage(ctx, None)
    cast_stage.build_cast(ctx)
    render.render(ctx)
    publish.assemble(ctx)
    typer.echo(f"Output in {ctx.dir / 'output'}\nUsage: {cost.actual(ctx.dir / 'usage.jsonl', ctx.settings)}")


@app.command()
def estimate(slug: Slug) -> None:
    """Estimate generation cost for a planned project."""
    ctx = _ctx(slug)
    typer.echo(cost.estimate(ctx.project, ctx.settings))


@app.command()
def usage(slug: Slug) -> None:
    """Show what a project has actually used so far."""
    ctx = _ctx(slug)
    typer.echo(cost.actual(ctx.dir / "usage.jsonl", ctx.settings))


@app.command(name="list")
def list_cmd() -> None:
    """List projects in the workspace, with the readable name of each finished video."""
    store = ProjectStore()
    for slug in store.list():
        ctx = Context(project=store.load(slug), store=store)
        done = (ctx.dir / "output" / "final.mp4").exists()
        typer.echo(f"{slug:32} {'videos/' + publish.readable_name(ctx) + '.mp4' if done else '(not finished)'}")


@app.command()
def videos() -> None:
    """Link every finished video into workspace/videos/ under a readable name (from its title),
    and rename finished `ref-<id>` project folders to `<title>-<id>`."""
    store = ProjectStore()
    for slug in store.list():
        ctx = _readable_folder(Context(project=store.load(slug), store=store))
        slug = ctx.project.slug
        path = publish.export_named(ctx)
        if path:
            typer.echo(f"{slug:32} -> {path}")


@app.command()
def models() -> None:
    """List the Gemini models your API key can use, and which ones Katha will pick."""
    from katha.ai.gemini import GeminiClient

    client = GeminiClient(get_settings())
    for name in client.available_models():
        typer.echo(name)
    typer.echo(
        "\nSelected: " + ", ".join(f"{r}={client.model(r)}" for r in ("text", "image", "tts", "video"))
    )


@app.command()
def voices(
    text: Annotated[
        str, typer.Option(help="Line to speak.")
    ] = "बहुत समय पहले की बात है, जब सृष्टि का आरंभ हो रहा था।",
    names: Annotated[str | None, typer.Option(help="Comma-separated voices (default: all).")] = None,
    language: str = "hi-IN",
) -> None:
    """Save a sample line in each voice to workspace/_voices/ so you can pick a narrator."""
    from katha.ai.gemini import GeminiClient
    from katha.voices import ALL

    settings = get_settings()
    client = GeminiClient(settings)
    out = settings.workspace / "_voices"
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted(_ids(names)) or ALL:
        wav = client.synthesize_speech(
            text, voice_name=name, language=language, style="Narrate like a warm Hindi storyteller."
        )
        (out / f"{name}.wav").write_bytes(wav)
        typer.echo(out / f"{name}.wav")


if __name__ == "__main__":
    app()
