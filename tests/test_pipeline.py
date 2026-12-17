import json
import shutil

import pytest

from katha.config import Settings
from katha.media import ffmpeg
from katha.models import Project
from katha.pipeline import cast, media, plan, publish, render
from katha.pipeline.context import Context
from katha.store import ProjectStore

from .fakes import SCRIPT, FakeAI

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture
def ctx(tmp_path):
    store = ProjectStore(tmp_path)
    project = store.create(Project(slug="brahma", title="Brahma", source_script=SCRIPT))
    settings = Settings(
        gemini_api_key="unused", workspace=tmp_path, width=640, height=360, fps=24, max_ai_video_shots=0,
        narrator_voice="", narrator_speed=0.0,  # ignore the developer's .env narrator choice
    )
    context = Context(project=project, store=store, settings=settings)
    fake = FakeAI()
    # Replace the cached providers: Gemini for text, and the image/voice providers.
    context.__dict__.update(ai=fake, images=fake, speech=fake)
    return context


def test_plan_builds_screenplay_and_assigns_voices(ctx):
    screenplay = plan.plan(ctx)
    assert [s.id for s in screenplay.scenes] == ["sc01", "sc02"]
    krishna, brahma = screenplay.character("krishna"), screenplay.character("brahma")
    assert krishna.voice and krishna.voice.voice_name != ctx.project.narrator.voice_name
    assert brahma.voice is None  # silent characters get no voice
    assert not any(shot.hero for _, shot in screenplay.all_shots())  # capped by budget 0
    saved = ctx.store.load("brahma")
    assert saved.screenplay == screenplay


@needs_ffmpeg
def test_full_pipeline_offline(ctx):
    plan.plan(ctx)
    cast.build_cast(ctx)
    render.render(ctx)
    publish.assemble(ctx)

    out = ctx.dir / "output"
    final = out / "final.mp4"
    assert final.exists()
    shots = [shot for _, shot in ctx.project.screenplay.all_shots()]
    expected = sum(s.audio_seconds + ctx.settings.shot_tail_seconds for s in shots)
    assert ffmpeg.duration(final) == pytest.approx(expected, abs=0.3)
    assert "ब्रह्मा" in (out / "final.srt").read_text(encoding="utf-8")
    assert json.loads((out / "metadata.json").read_text(encoding="utf-8"))["title"] == "T"
    assert not (out / "thumbnail.png").exists()

    # Every keyframe was drawn with the sheets of the characters in it.
    fake: FakeAI = ctx.ai
    keyframe_refs = [refs for kind, refs in fake.calls if kind == "image" and "sheet" in refs]
    assert any("Krishna (character sheet)" in r for r in keyframe_refs)
    # The narrator and Krishna each kept one voice throughout.
    voices = [v for kind, v in fake.calls if kind == "tts"]
    assert len(set(voices)) == 2


@needs_ffmpeg
def test_rerun_skips_finished_work(ctx):
    plan.plan(ctx)
    cast.build_cast(ctx)
    render.render(ctx)
    fake: FakeAI = ctx.ai
    before = len(fake.calls)
    cast.build_cast(ctx)
    render.render(ctx)
    assert len(fake.calls) == before  # nothing paid for twice

    render.render(ctx, redo={"sc01_01"})
    new_calls = fake.calls[before:]
    assert [k for k, _ in new_calls] == ["tts", "image"]


def test_render_refuses_without_character_sheets(ctx):
    plan.plan(ctx)
    with pytest.raises(RuntimeError, match="Missing character sheets"):
        render.render(ctx)


@needs_ffmpeg
def test_reused_shot_shares_picture_and_moves_differently(ctx):
    fake: FakeAI = ctx.ai
    fake.reuse_second_shot = True
    plan.plan(ctx)
    cast.build_cast(ctx)
    render.render(ctx)
    first, second = ctx.project.screenplay.scenes[0].shots
    assert second.new_image is False
    assert second.image == first.image  # no extra image generated
    assert second.motion != first.motion
    keyframes = [r for kind, r in fake.calls if kind == "image" and "location" in r]
    assert len(keyframes) == 3  # sc01_01, sc02_01, sc02_02 (sc01_02 reused)


def test_kokoro_project_gets_kokoro_voices(ctx):
    ctx.project.voice_provider = "kokoro"
    plan.plan(ctx)
    assert ctx.project.voice_provider == "kokoro"
    assert ctx.project.narrator.voice_name == "hf_alpha"  # Aoede (female) mapped by gender
    krishna = ctx.project.screenplay.character("krishna")
    assert krishna.voice.voice_name == "hm_omega"  # male character keeps a male voice


def test_switching_voice_provider_keeps_speakers_distinct(ctx):
    from katha.voices import switch_provider

    plan.plan(ctx)  # Gemini voices
    switch_provider(ctx.project, "kokoro")
    narrator = ctx.project.narrator.voice_name
    krishna = ctx.project.screenplay.character("krishna").voice.voice_name
    assert (narrator, krishna) == ("hf_alpha", "hm_omega")


@needs_ffmpeg
def test_revoice_keeps_pictures_and_redoes_voice(ctx):
    plan.plan(ctx)
    cast.build_cast(ctx)
    render.render(ctx)
    images = len(_image_calls(ctx))
    lines = render.revoice(ctx, 0.85)
    assert lines > 0 and ctx.project.narrator.speed == 0.85
    assert all(s.audio is None and s.clip is None for _, s in ctx.project.screenplay.all_shots())
    render.render(ctx)
    assert len(_image_calls(ctx)) == images  # no picture drawn again
    assert all(s.clip for _, s in ctx.project.screenplay.all_shots())


def test_narrator_voice_setting_overrides_preset(ctx):
    ctx.project.voice_provider = "kokoro"
    ctx.settings = ctx.settings.model_copy(update={"narrator_voice": "hf_beta", "narrator_speed": 1.1})
    plan.plan(ctx)
    assert (ctx.project.narrator.voice_name, ctx.project.narrator.speed) == ("hf_beta", 1.1)


def test_slow_reference_pacing_is_clamped(ctx):
    from katha.presets import get_preset

    style, _ = get_preset("story")
    style.avg_shot_seconds = 35.0  # an audio-story reference holding each picture for 35 s
    ctx.project.style = style
    plan.plan(ctx)
    assert ctx.project.style.avg_shot_seconds == 8.0


def _image_calls(ctx):
    return [c for c in ctx.ai.calls if c[0] == "image"]


@needs_ffmpeg
def test_real_photo_replaces_drawn_picture_and_is_credited(ctx):
    from PIL import Image

    plan.plan(ctx)
    cast.build_cast(ctx)
    (ctx.dir / "media").mkdir()
    Image.new("RGB", (1200, 800), (200, 150, 50)).save(ctx.dir / "media" / "dwarka_photo.jpg")
    assert media.scan_folder(ctx) == 1
    media.describe(ctx)
    ctx.ai.media_for = {"sc01_01": "dwarka_photo", "sc01_02": "no_such_item"}
    assert media.match(ctx) == 1

    before = len(_image_calls(ctx))
    render.render(ctx)
    shots = {shot.id: shot for _, shot in ctx.project.screenplay.all_shots()}
    assert shots["sc01_01"].image == "media/dwarka_photo.jpg"  # not drawn
    assert shots["sc01_02"].image == "shots/sc01_02.png"  # unknown id ignored: drawn
    assert len(_image_calls(ctx)) - before == 3  # sc01_02, sc02_01, sc02_02

    # Unassigning the photo falls back to drawing once; a later render never redraws.
    ctx.ai.media_for = {}
    media.match(ctx)
    render.render(ctx)
    render.render(ctx)
    assert shots_image(ctx, "sc01_01") == "shots/sc01_01.png"
    assert len(_image_calls(ctx)) - before == 4

    ctx.ai.media_for = {"sc01_01": "dwarka_photo"}
    media.match(ctx)
    render.render(ctx)
    publish.assemble(ctx)
    description = json.loads((ctx.dir / "output" / "metadata.json").read_text("utf-8"))["description"]
    assert "dwarka_photo" in description and "credits" in description


def shots_image(ctx, shot_id):
    return next(s.image for _, s in ctx.project.screenplay.all_shots() if s.id == shot_id)


@needs_ffmpeg
def test_real_clip_continues_across_shots_that_share_it(ctx):
    ctx.ai.reuse_second_shot = True
    plan.plan(ctx)
    cast.build_cast(ctx)
    (ctx.dir / "media").mkdir()
    ffmpeg.run(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=640x360:rate=24:duration=6",
            "-pix_fmt",
            "yuv420p",
            str(ctx.dir / "media" / "match.mp4"),
        ]
    )
    media.scan_folder(ctx)
    media.describe(ctx)
    ctx.ai.media_for = {"sc01_01": "match"}
    media.match(ctx)
    render.render(ctx)

    first, second = ctx.project.screenplay.scenes[0].shots
    assert first.media == second.media == "media/match.mp4"
    assert first.media_start == 0.0
    assert second.media_start == pytest.approx(first.audio_seconds + ctx.settings.shot_tail_seconds)
    assert ffmpeg.duration(ctx.path(second.clip)) == pytest.approx(
        second.audio_seconds + ctx.settings.shot_tail_seconds, abs=0.1
    )


@needs_ffmpeg
def test_photos_only_project_never_draws(ctx):
    from PIL import Image

    ctx.project.image_provider = "photos"
    plan.plan(ctx)
    cast.build_cast(ctx)  # skipped: no sheets
    with pytest.raises(RuntimeError, match="no photo"):
        render.render(ctx)

    (ctx.dir / "media").mkdir()
    for name, colour in (("ground", (30, 140, 40)), ("crowd", (150, 30, 30))):
        Image.new("RGB", (1200, 800), colour).save(ctx.dir / "media" / f"{name}.jpg")
    media.scan_folder(ctx)
    media.describe(ctx)
    ctx.ai.media_for = {"sc01_01": "ground"}  # everything else must still get a photo
    assert media.match(ctx) == 4

    render.render(ctx)
    publish.assemble(ctx)
    assert not _image_calls(ctx)
    assert all(s.image.startswith("media/") for _, s in ctx.project.screenplay.all_shots())
    assert not (ctx.dir / "output" / "thumbnail.png").exists()


def test_story_note_replaces_the_reference_plot(ctx):
    """A note starting with STORY: tells a different story: the reference's beats are not used."""
    from katha.pipeline import reference
    from katha.presets import get_preset

    analysis = reference.ReferenceAnalysis(
        preset="mythology",
        style=get_preset("mythology")[0],
        story=reference.StoryOutline(
            duration_seconds=120, language="hi", characters=[], ending="Hanuman meets Shiva",
            beats=[reference.StoryBeat(event="Ram's horse reaches Devpur", approx_seconds=120)],
        ),
    )
    prompts_seen: list[str] = []

    class AI:
        def generate_json(self, prompt, schema, **_):
            prompts_seen.append(prompt)
            if schema is reference.StoryOutline:
                return reference.StoryOutline(
                    duration_seconds=99, language="hi", characters=[], ending="Lakshman wakes",
                    beats=[reference.StoryBeat(event="Hanuman lifts the Sanjeevani mountain", approx_seconds=120)],
                )
            return reference.PartText(text="शब्द " * 300)

    ctx.__dict__["ai"] = AI()
    reference.write_script(ctx, analysis, notes="STORY: the Sanjeevani race", minutes=None)
    assert "the Sanjeevani race" in prompts_seen[0]
    assert "Sanjeevani mountain" in prompts_seen[1] and "Devpur" not in prompts_seen[1]
    assert (ctx.dir / "reference" / "story.json").exists()

    prompts_seen.clear()  # without STORY: the reference's own beats are retold
    reference.write_script(ctx, analysis, notes="FORMAT: countdown", minutes=None)
    assert "Devpur" in prompts_seen[0]
