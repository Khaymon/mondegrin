"""Recording aspects available to the analysis CLI."""

from mondegrin.aspects.audio_length import AudioLength
from mondegrin.aspects.background_noise import (
    BackgroundNoise,
    OverallQuality,
    SpeechQuality,
)
from mondegrin.aspects.base import Aspect, Partition
from mondegrin.aspects.lexical_rarity import LexicalRarity
from mondegrin.aspects.non_speech_ratio import NonSpeechRatio
from mondegrin.aspects.reference_length import ReferenceLength
from mondegrin.aspects.words_per_second import WordsPerSecond

ASPECTS: dict[str, type[Aspect]] = {
    "lexical_rarity": LexicalRarity,
    "speech_quality": SpeechQuality,
    "overall_quality": OverallQuality,
    "background_noise": BackgroundNoise,
    "reference_length": ReferenceLength,
    "audio_length": AudioLength,
    "words_per_second": WordsPerSecond,
    "non_speech_ratio": NonSpeechRatio,
}

__all__ = [
    "ASPECTS",
    "Aspect",
    "AudioLength",
    "BackgroundNoise",
    "LexicalRarity",
    "NonSpeechRatio",
    "OverallQuality",
    "SpeechQuality",
    "Partition",
    "ReferenceLength",
    "WordsPerSecond",
]
