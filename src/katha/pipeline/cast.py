"""Stage 2: reference images that every shot is drawn from.

- One multi-view sheet per character: the identity anchor passed into every shot they appear in.
- One background plate per location: keeps a place looking the same across its shots.

These are generated once and reused. Review them before rendering; to redo one, pass its id in
`redo` (or delete its file) and run the stage again.
"""

from __future__ import annotations

import logging

from katha.ai import prompts
from katha.pipeline.context import Context

log = logging.getLogger(__name__)


def build_cast(ctx: Context, redo: set[str] | None = None) -> None:
    redo = redo or set()
    screenplay, style = ctx.project.screenplay, ctx.project.style
    if not screenplay or not style:
        raise RuntimeError("Run `katha plan` first.")
    if ctx.photos_only:
        log.info("Real photos only: no character sheets or location plates")
        return

    for character in screenplay.characters:
        relative = f"characters/{character.id}.png"
        if character.id not in redo and ctx.has(relative):
            character.reference_image = relative
            continue
        log.info("Character sheet: %s", character.name)
        image = ctx.images.generate_image(prompts.character_sheet(character, style), aspect_ratio="16:9")
        ctx.path(relative).write_bytes(image)
        character.reference_image = relative
        ctx.save()

    if ctx.project.image_provider == "local" and not ctx.settings.local_location_reference:
        ctx.save()
        return  # unused: the local model is given the location in words (see render._keyframe)
    for location in screenplay.locations:
        relative = f"characters/location_{location.id}.png"
        if location.id not in redo and ctx.has(relative):
            continue
        log.info("Location plate: %s", location.name)
        image = ctx.images.generate_image(prompts.location_plate(location, style), aspect_ratio="16:9")
        ctx.path(relative).write_bytes(image)
    ctx.save()


def location_plate(ctx: Context, location_id: str) -> str | None:
    relative = f"characters/location_{location_id}.png"
    return relative if ctx.has(relative) else None
