# Katha Studio

Turn a script into a narrated, illustrated YouTube video in an Indian storytelling style
(mythology, history, book stories, cricket). The look and voice of every character stay
consistent from the first shot to the last.

```
script.txt ──► plan ──► cast ──► render ──► assemble ──► final.mp4 + captions + metadata + thumbnail
             (text)   (sheets)  (per shot)   (ffmpeg)
```

## Quick start

```bash
cd katha-studio
python3 -m venv .venv && .venv/bin/pip install -e '.[local,dev]'
brew install ffmpeg espeak-ng   # espeak-ng: Hindi pronunciation for the free Kokoro voice
cp .env.example .env            # add GEMINI_API_KEY from https://aistudio.google.com/apikey

# Fully free (only ~₹1-2 of Gemini text for planning): local images + local voice
.venv/bin/katha new "Brahma Ka Ahankar" --topic "Brahma visits Krishna in Dwarka..." \
    --minutes 3 --images local --voice kokoro
#   -> read/edit workspace/brahma-ka-ahankar/script.txt  (or use --script my_script.txt)
.venv/bin/katha plan brahma-ka-ahankar     # prints a ₹ estimate; edit project.json if needed
.venv/bin/katha cast brahma-ka-ahankar     # character sheets: check them before going on
.venv/bin/katha render brahma-ka-ahankar
.venv/bin/katha assemble brahma-ka-ahankar # -> workspace/brahma-ka-ahankar/output/final.mp4
```

`katha run <slug>` runs every stage in order. Every stage is resumable: finished work is
never regenerated (or paid for) twice. Use `--redo <ids>` on `cast` or `render` to regenerate
specific characters or shots.

## From a reference video, overnight

Give a reference YouTube video; get your own full-length video of the same story by morning.

```bash
cp queue.example.txt queue.txt          # one line per video:  URL | your tweaks
nohup scripts/overnight.sh queue.txt &   # Mac stays awake; log in workspace/_logs/
```

Finished videos are also put in `workspace/videos/`, named after their English title
(e.g. `when-hanuman-fought-lord-shiva.mp4` with its `.srt` and `.json`). These are hard links,
so they take no extra space. `katha list` shows which name belongs to which project, and
`katha videos` relinks every finished project.
Project folders are named the same way once a video is finished (`workspace/<title>-<video id>/`,
e.g. `why-pluto-is-not-a-planet-7rsaqyoymck/`); a folder still called `ref-<video id>` is unfinished.

One video in the background, with your own project name (returns at once, prints the log path):

```bash
scripts/make-video.sh <youtube-url> <project-name> "your tweaks"            # real photos only
IMAGES=local scripts/make-video.sh <youtube-url> <project-name> "tweaks"    # drawn on this Mac
```

Or in the foreground: `katha make <url> --slug <name> --images local --voice kokoro --notes "your tweaks"`.
To review the script before rendering: `katha from-video <url> ...`, edit `script.txt`, then
`katha run <slug> --yes`.

What happens:
1. **Gemini watches the video once** at low resolution (about ₹1-2 for a 15-20 minute video) and
   returns its style and its story as beats in neutral words, with timings. No transcript is
   taken. Beats that are the creator's own inventions (their commentary, invented characters,
   channel pitch) are flagged and replaced with your own.
2. **An original script of the same length** is written part by part (~2.5 minutes each), in
   fresh words, following the same story with your `--notes` tweaks.
3. Plan, character sheets, shots, voice and assembly then run as usual. With `--images local
   --voice kokoro` that's free; a 17-minute video takes about 3-4 hours on an M5.

Everything is resumable: if the Mac restarts, run the same command or queue again. Keep the Mac
plugged in; closing the lid sleeps it unless an external display is attached.

**Copyright:** the underlying traditional story is free to retell. The pipeline never copies the
reference's narration, and it avoids reusing the reference's title. Still, read the script before
publishing and make it yours, because YouTube judges channels on originality.

## Real photos and clips instead of drawn pictures

```bash
katha media <slug> -q "Headingley cricket ground" -q "Sachin Tendulkar"   # or no -q: suggested
katha render <slug> && katha assemble <slug>                              # minutes, no drawing
```

- Searches **Wikimedia Commons** and keeps only files whose licence allows reuse with credit
  (CC0, CC BY, CC BY-SA, public domain, GODL-India). It downloads slowly, as Wikimedia asks; if
  it is told to pause, it waits as long as asked (often 10 minutes), so leave it running.
- `--images photos` (the default of `scripts/make-video.sh`) draws **nothing**: no character
  sheets, every picture is a real photo. It refuses to render with too few photos (fewer than
  one per ~4 pictures) instead of making a repetitive video.
- `katha media <slug> --from <other-project>` reuses another project's photos; downloads are
  also cached in `~/.cache/katha/commons`, so a photo is fetched once.
- Also takes **your own files**: put photos or `.mp4` clips you own or licensed in
  `workspace/<slug>/media/` and fill in their credit in `media/library.json`.
- Gemini looks at each item once (~₹0.5 for 40 items), drops off-topic ones, and matches the
  rest to the plan's pictures. Pictures without a match stay drawn. A clip that spans several
  lines keeps playing instead of restarting.
- **Credits** for every item used are added to the YouTube description on `assemble`.
- Never use footage you don't have rights to (TV broadcasts, other channels' videos): a credit
  line does not make it usable, and Content ID matches it.

## Providers: choose per project

| | `--images gemini` | `--images local` |
|---|---|---|
| What | Gemini 2.5 Flash Image | FLUX.2-klein-4B on this Mac (Apache-2.0) |
| Cost | about ₹3.5 per picture | ₹0 |
| Speed | ~10 s per picture | ~20-40 s per picture (M5) |
| Consistency | best | good (also uses the character sheets as references) |
| Setup | none | one-time ~16 GB download on first use |

| | `--voice kokoro` (default) | `--voice gemini` |
|---|---|---|
| What | Kokoro-82M on this Mac (Apache-2.0) | Gemini 2.5 TTS |
| Cost | ₹0 | about ₹1.3 per minute |
| Voices | 2 Hindi male, 2 Hindi female | 28 voices, follows a delivery direction |

Switch an existing project with `katha set <slug> --voice kokoro` (re-voices every shot on the
next render, keeping the pictures) or `--images local` (applies to pictures not made yet).

## How each stage works

| Stage | What it does | Cost |
|---|---|---|
| `plan` | (Optional) watches the reference video and adapts a style preset; that's style only, never its story. Writes a **bible**: cast with fixed visual descriptions, recurring locations, and scenes, each with its slice of your script. Then splits each scene into **shots**: narration line, speaker, who is visible, framing, camera move. Code checks every answer (unknown ids, dropped script text, overlong lines). On failure the model gets one repair attempt. | text only, cents |
| `cast` | One **multi-view character sheet** per character and one **background plate** per location. | 1 image each |
| `render` | Per shot: **narration first** (its length sets the clip length), then the **keyframe**, drawn with the sheets of everyone in frame, the location plate and the previous shot as references. Then the **clip**: a slow pan/zoom over the keyframe (free, local ffmpeg). Shots marked `hero` can use AI video (Veo), within a budget. | 1 image + TTS per shot |
| `assemble` | Joins clips, ducks the music bed under narration, normalises loudness to -14 LUFS, and writes exact `.srt` captions, YouTube title/description/tags with chapters, and a thumbnail. | 1 text + 1 image |

### Consistency

- **Characters**: the fixed `visual_description` and `wardrobe` text goes into every prompt, *and*
  the character sheet image is attached to every shot the character appears in. Each prompt names
  who may appear ("Only these characters appear…"), so extra people don't slip in. Each main
  character gets a dominant colour no one else uses. Rendering refuses to start if a sheet is missing.
- **Places and look**: location plates, a fixed style guide on every prompt, and the previous
  keyframe as a lighting/grading reference.
- **Voice**: the narrator and each speaking character always use the same Gemini voice and the
  same delivery instruction. Voices are assigned from fixed pools, so no two speakers share one.
  Final loudness normalisation evens out level differences between lines. Run `katha voices` to
  hear every voice, then set `narrator.voice_name` in `project.json`.

## Cost

Pictures are almost all of the cost, so:
- **One picture is reused across ~2 lines** (`new_image: false` in the plan): the camera move
  changes, so it reads as a new shot. Raise `KATHA_IMAGE_SECONDS` to reuse more.
- **Voice is free** with Kokoro; **images are free** with `--images local`.
- **Planning** (script, cast, shots) is a few Gemini text calls: about ₹1-2 per video.
- **AI video is off** (`KATHA_MAX_AI_VIDEO_SHOTS=0`).

`katha plan` prints an estimate in ₹ and `katha usage <slug>` shows what was recorded. Both use
approximate list prices from `config.py`. They are **not your bill**. Check Google Cloud Billing →
Reports (group by SKU) and correct the `KATHA_PRICE_*` values in `.env` if they differ.

## Configuration

All settings are environment variables with the `KATHA_` prefix (see `src/katha/config.py`):
model names, resolution, AI-video budget, parallel workers, loudness target, prices. If a
configured model is retired, Katha picks the newest available model of the same family and
logs the swap.

Presets live in `src/katha/presets.py` and prompts in `src/katha/ai/prompts.py`. Tune tone and
art direction there, not in pipeline code.

## Project layout

```
src/katha/
  cli.py              commands
  config.py           settings
  models.py           Project / Screenplay / Shot … (saved as project.json)
  store.py            workspace folders, atomic saves
  presets.py          style + narrator per genre
  voices.py           voice pools and assignment
  cost.py             estimate and actual usage
  ai/gemini.py        the only module that talks to Gemini (retries, usage ledger)
  ai/model_resolver.py
  ai/prompts.py       all prompt text
  media/ffmpeg.py     clip rendering, joining, mastering
  media/subtitles.py  .srt from shot timings
  pipeline/           plan → cast → render → publish
tests/                offline tests with a fake AI client (no key, no cost)
```

## Monetization and copyright

- **Reference videos set the style, not the content.** The analysis prompt extracts genre,
  pacing, art direction and structure. It is told not to transcribe or retell the reference.
  Write your own script, or use `--rewrite` to turn notes into original narration. Retelling
  a public-domain story (Puranas, epics, history) in your own words and visuals is fine.
  Re-voicing someone else's script is not.
- **Music**: only use tracks you have rights to (YouTube Audio Library, licensed packs).
- **Cricket**: no broadcast footage, logos or real players' likenesses; the cricket preset
  draws generic players. Real names in narration are fine for factual recaps.
- **YouTube policy**: when uploading, mark the video as containing altered/synthetic content.
  Mass-produced, repetitive videos can be demonetized as "inauthentic content", so original
  scripts and editorial voice matter more than volume.

## Tests

```bash
.venv/bin/pytest          # runs the whole pipeline offline with a fake AI client
.venv/bin/ruff check src tests
```
