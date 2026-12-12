"""Recording aspects available to the analysis CLI."""

from typing import Annotated

from pydantic import Field

from mondegrin.aspects.audio_length import AudioLength
from mondegrin.aspects.background_noise import (
    BackgroundNoise,
    OverallQuality,
    SpeechQuality,
)
from mondegrin.aspects.base import Aspect, Partition
from mondegrin.aspects.lexical_rarity import LexicalRarity
from mondegrin.aspects.named_entity_presence import NamedEntityPresence
from mondegrin.aspects.non_speech_ratio import NonSpeechRatio
from mondegrin.aspects.overlapping_speech_ratio import OverlappingSpeechRatio
from mondegrin.aspects.reference_length import ReferenceLength
from mondegrin.aspects.words_per_second import WordsPerSecond

ConfiguredAspect = Annotated[
    AudioLength
    | BackgroundNoise
    | LexicalRarity
    | NamedEntityPresence
    | NonSpeechRatio
    | OverlappingSpeechRatio
    | OverallQuality
    | ReferenceLength
    | SpeechQuality
    | WordsPerSecond,
    Field(discriminator="type"),
]

__all__ = [
    "ConfiguredAspect",
    "Aspect",
    "AudioLength",
    "BackgroundNoise",
    "LexicalRarity",
    "NamedEntityPresence",
    "NonSpeechRatio",
    "OverlappingSpeechRatio",
    "OverallQuality",
    "SpeechQuality",
    "Partition",
    "ReferenceLength",
    "WordsPerSecond",
]
