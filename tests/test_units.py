import pytest

from katha.ai.model_resolver import resolve
from katha.media.subtitles import build_srt
from katha.models import Location
from katha.pipeline.plan import (
    Bible,
    CharacterDraft,
    SceneOutline,
    ShotDraft,
    ShotList,
    check_bible,
    check_shots,
    split_passages,
)
from katha.store import slugify


def test_resolver_keeps_available_model():
    assert resolve("text", "gemini-2.5-flash", ["models/gemini-2.5-flash"]) == "gemini-2.5-flash"


def test_resolver_picks_newest_stable_of_family():
    available = [
        "models/gemini-2.5-flash",
        "models/gemini-3.1-flash",
        "models/gemini-3.1-pro",
        "models/gemini-3.2-flash-image-preview",
        "models/gemini-3.1-flash-image",
    ]
    assert resolve("text", "gemini-9-flash", available) == "gemini-3.1-flash"
    assert resolve("image", "missing", available) == "gemini-3.2-flash-image-preview"


def test_resolver_without_listing_keeps_configured():
    assert resolve("tts", "x-tts", []) == "x-tts"


def test_srt_splits_long_lines_and_keeps_timing():
    text = "यह एक बहुत लंबी पंक्ति है जो कई शब्दों से बनी है और इसे छोटे हिस्सों में बाँटा जाना चाहिए। दूसरा वाक्य।"
    srt = build_srt([(text, 10.0, 16.0)])
    blocks = srt.strip().split("\n\n")
    assert len(blocks) >= 2
    assert blocks[0].splitlines()[1].startswith("00:00:10,000")
    assert blocks[-1].splitlines()[1].endswith("00:00:16,000")


def test_slugify():
    assert slugify("Infinite Brahmas: Part 1") == "infinite-brahmas-part-1"
    assert slugify("अनगिनत ब्रह्मा") == "project"


def _bible(last_passage: int = 2) -> Bible:
    return Bible(
        title="t",
        logline="l",
        characters=[
            CharacterDraft(id="a", name="A", role="r", visual_description="v", wardrobe="w", speaks=False)
        ],
        locations=[Location(id="x", name="X", description="d")],
        scenes=[
            SceneOutline(
                id="sc01",
                title="s",
                location_id="x",
                time_of_day="day",
                mood="m",
                first_passage=1,
                last_passage=last_passage,
            )
        ],
    )


def test_split_passages_splits_lines_and_long_paragraphs():
    long_line = " ".join(["शब्द"] * 50 + ["।"] + ["शब्द"] * 50 + ["।"])
    passages = split_passages(f"पहली पंक्ति।\n\n{long_line}")
    assert passages[0] == "पहली पंक्ति।"
    assert len(passages) == 3  # the 100-word line is split at its sentence end


def test_check_bible_flags_gaps_and_bad_location():
    passages = ["one", "two"]
    assert check_bible(_bible(2), passages) == []
    assert any("must end at passage 2" in i for i in check_bible(_bible(1), passages))
    bad = _bible(2)
    bad.scenes[0].location_id = "nowhere"
    assert any("unknown location" in i for i in check_bible(bad, passages))


def test_check_shots_flags_unknown_ids_and_invisible_speaker():
    shots = ShotList(
        shots=[
            ShotDraft(
                id="sc01_01", narration="hi", speaker="a", characters=[], visual_prompt="p", motion="push_in"
            ),
            ShotDraft(
                id="sc01_02", narration="hi", characters=["ghost"], visual_prompt="p", motion="push_in"
            ),
        ]
    )
    issues = check_shots(shots, _bible(), words_per_shot=10, scene_id="sc01")
    assert any("must be visible" in i for i in issues)
    assert any("ghost" in i for i in issues)


def test_gemini_switches_to_free_key_when_credit_runs_out(monkeypatch):
    from google.genai import errors

    from katha.ai import gemini
    from katha.config import Settings

    made: list[str] = []
    monkeypatch.setattr(gemini.GeminiClient, "_make_client", lambda self, key: made.append(key) or key)
    monkeypatch.setattr(gemini.time, "sleep", lambda _: None)
    client = gemini.GeminiClient(Settings(gemini_api_key="paid", gemini_free_api_key="free"))

    def call():
        if client._client == "paid":
            raise errors.ClientError(402, {"error": {"message": "credits depleted"}})
        return "ok"

    assert client._retry(call) == "ok"
    assert made == ["paid", "free"]

    # With no free key left, a 402 is final.
    with pytest.raises(errors.ClientError):
        client._retry(lambda: (_ for _ in ()).throw(errors.ClientError(402, {"error": {}})))


def test_gemini_moves_to_next_free_key_on_daily_quota(monkeypatch):
    from google.genai import errors

    from katha.ai import gemini
    from katha.config import Settings
    from pydantic import BaseModel

    class Out(BaseModel):
        ok: bool

    monkeypatch.setattr(gemini.GeminiClient, "_make_client", lambda self, key: key)
    client = gemini.GeminiClient(
        Settings(gemini_api_key="", gemini_free_api_key="free1, free2", text_model="a", text_fallback_models=["b"])
    )
    monkeypatch.setattr(client, "model", lambda role: "a")
    client._available = ["a", "b"]
    daily = {"error": {"details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProject"}]}]}}
    used: list[tuple[str, str]] = []

    def fake(prompt, schema, system, extra, temp, model, low):
        used.append((client._client, model))
        if client._client == "free1":
            raise errors.ClientError(429, daily)
        return Out(ok=True)

    monkeypatch.setattr(client, "_generate_json", fake)
    assert client.generate_json("p", Out).ok
    assert used == [("free1", "a"), ("free2", "a")]  # same best model, next key


def test_retry_after_reads_server_delay():
    from google.genai import errors

    from katha.ai.gemini import _retry_after

    info = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}
    body = {"error": {"details": [info]}}
    assert _retry_after(errors.ClientError(429, body)) == 38.0
    assert _retry_after(errors.ClientError(429, {"error": {}})) is None


def test_text_model_falls_back_when_daily_quota_is_used_up(monkeypatch):
    from google.genai import errors
    from pydantic import BaseModel

    from katha.ai import gemini
    from katha.config import Settings

    class Ok(BaseModel):
        ok: bool

    monkeypatch.setattr(gemini.GeminiClient, "_make_client", lambda self, key: key)
    client = gemini.GeminiClient(
        Settings(gemini_api_key="k", gemini_free_api_key="", text_model="a", text_fallback_models=["b", "c"])
    )
    client._resolved = {"text": "a"}
    client._available = ["a", "c"]  # "b" is not offered to this key
    violation = {"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}
    daily = {"error": {"details": [{"violations": [violation]}]}}
    tried: list[str] = []

    def fake(prompt, schema, system, extra_parts, temperature, model, low):
        tried.append(model)
        if model == "a":
            raise errors.ClientError(429, daily)
        return Ok(ok=True)

    monkeypatch.setattr(client, "_generate_json", fake)
    assert client.generate_json("p", Ok).ok
    assert client.generate_json("p", Ok).ok
    assert tried == ["a", "c", "c"]


def test_overloaded_models_are_retried_after_a_pause(monkeypatch):
    from google.genai import errors
    from pydantic import BaseModel

    from katha.ai import gemini
    from katha.config import Settings

    class Ok(BaseModel):
        ok: bool

    monkeypatch.setattr(gemini.GeminiClient, "_make_client", lambda self, key: key)
    waits: list[float] = []
    monkeypatch.setattr(gemini.time, "sleep", waits.append)
    client = gemini.GeminiClient(Settings(gemini_api_key="k", gemini_free_api_key="", text_model="a", text_fallback_models=["b"]))
    client._resolved, client._available = {"text": "a"}, ["a", "b"]
    tried: list[str] = []

    def fake(prompt, schema, system, extra_parts, temperature, model, low):
        tried.append(model)
        if len(tried) <= 2:  # both busy at first
            raise errors.ServerError(503, {"error": {"message": "high demand"}})
        return Ok(ok=True)

    monkeypatch.setattr(client, "_generate_json", fake)
    assert client.generate_json("p", Ok).ok
    assert tried == ["a", "b", "a"]
    assert waits == [client.settings.overload_wait_seconds]


def test_finished_reference_project_gets_readable_folder_and_is_still_found(tmp_path):
    from katha.cli import _project_for, _readable_folder
    from katha.config import Settings
    from katha.models import Project, YouTubeMetadata
    from katha.pipeline.context import Context
    from katha.store import ProjectStore

    store = ProjectStore(tmp_path)
    url = "https://www.youtube.com/watch?v=7rsaqyOyMCk&t=185s"
    project = store.create(Project(slug="ref-7rsaqyoymck", title="t", source_script="", reference_url=url))
    ctx = Context(project=project, store=store, settings=Settings(gemini_api_key="x", workspace=tmp_path))
    assert _readable_folder(ctx).project.slug == "ref-7rsaqyoymck"  # unfinished: unchanged

    project.metadata = YouTubeMetadata(
        title="प्लूटो | Why Pluto Is Not A Planet", description="", tags=[], thumbnail_prompt=""
    )
    (ctx.dir / "output" / "final.mp4").write_bytes(b"video")
    ctx = _readable_folder(ctx)
    assert ctx.project.slug == "why-pluto-is-not-a-planet-7rsaqyoymck"
    assert (tmp_path / "why-pluto-is-not-a-planet-7rsaqyoymck" / "output" / "final.mp4").exists()
    assert store.load("why-pluto-is-not-a-planet-7rsaqyoymck").slug == ctx.project.slug
    assert _project_for(store, "https://youtu.be/7rsaqyOyMCk") == ctx.project.slug  # resume finds it
