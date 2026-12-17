"""Voice pools per provider. Speaking characters get voices from these pools in a fixed order, so
the same project always gets the same voices, and no speaker shares the narrator's voice while
the pool has room.

Gemini: 28 prebuilt voices. Kokoro: two Hindi male and two Hindi female voices, so with Kokoro
at most one male and one female character can have a voice distinct from the narrator; any
further speakers reuse a voice at a different speed.
"""

from __future__ import annotations

import logging

from katha.config import VoiceProviderName
from katha.models import Character, VoiceProfile

log = logging.getLogger(__name__)

GEMINI_MALE = [
    "Charon",
    "Orus",
    "Puck",
    "Fenrir",
    "Iapetus",
    "Algieba",
    "Rasalgethi",
    "Alnilam",
    "Schedar",
    "Enceladus",
    "Umbriel",
    "Achird",
    "Sadaltager",
    "Algenib",
]
GEMINI_FEMALE = [
    "Kore",
    "Aoede",
    "Leda",
    "Zephyr",
    "Despina",
    "Callirrhoe",
    "Autonoe",
    "Erinome",
    "Laomedeia",
    "Achernar",
    "Gacrux",
    "Pulcherrima",
    "Vindemiatrix",
    "Sulafat",
]

POOLS: dict[str, dict[str, list[str]]] = {
    "gemini": {"male": GEMINI_MALE, "female": GEMINI_FEMALE},
    "kokoro": {"male": ["hm_omega", "hm_psi"], "female": ["hf_alpha", "hf_beta"]},
}

ALL = GEMINI_MALE + GEMINI_FEMALE  # Gemini voices, for `katha voices`


def gender_of(voice_name: str) -> str:
    for pools in POOLS.values():
        for gender, names in pools.items():
            if voice_name in names:
                return gender
    return "male"


def for_provider(profile: VoiceProfile, provider: VoiceProviderName) -> VoiceProfile:
    """The same voice expressed for `provider`: unchanged if it already belongs there,
    otherwise the provider's first voice of the same gender (keeps old projects working)."""
    pools = POOLS[provider]
    if any(profile.voice_name in names for names in pools.values()):
        return profile
    return profile.model_copy(update={"voice_name": pools[gender_of(profile.voice_name)][0]})


def assign_voices(
    characters: list[Character], genders: dict[str, str], narrator: VoiceProfile, provider: VoiceProviderName
) -> None:
    """Give a voice to each character listed in `genders` (id -> 'male' | 'female')."""
    used = {narrator.voice_name}
    for character in characters:
        if character.voice:
            used.add(character.voice.voice_name)
            continue
        gender = genders.get(character.id)
        if not gender:
            continue
        pool = POOLS[provider]["female" if gender == "female" else "male"]
        free = [v for v in pool if v not in used]
        name = free[0] if free else pool[-1]
        speed = 1.0 if free else 1.12  # a reused voice is at least made to sound different
        if not free:
            log.warning(
                "Not enough distinct %s %s voices; %s shares %s at a faster speed",
                provider,
                gender,
                character.name,
                name,
            )
        used.add(name)
        character.voice = VoiceProfile(
            voice_name=name,
            # Kept short: TTS models may read a long direction aloud.
            style=f"Say in character as {character.name}, {character.role}",
            speed=speed,
        )


def switch_provider(project, provider: VoiceProviderName) -> None:
    """Move a project's narrator and character voices to another provider, keeping each
    speaker's gender and keeping speakers distinct from each other."""
    project.voice_provider = provider
    if project.narrator:
        project.narrator = for_provider(project.narrator, provider)
    if not project.screenplay or not project.narrator:
        return
    genders = {}
    for character in project.screenplay.characters:
        if character.voice:
            genders[character.id] = gender_of(character.voice.voice_name)
            character.voice = None
    assign_voices(project.screenplay.characters, genders, project.narrator, provider)
