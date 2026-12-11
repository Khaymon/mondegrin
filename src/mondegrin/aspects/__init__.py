"""Recording aspects available to the analysis CLI."""

from .audio_length import AudioLength
from .background_noise import BackgroundNoise
from .base import Aspect, Partition
from .non_speech_ratio import NonSpeechRatio
from .reference_length import ReferenceLength
from .words_per_second import WordsPerSecond

ASPECTS: dict[str, type[Aspect]] = {
    "background_noise": BackgroundNoise,
    "reference_length": ReferenceLength,
    "audio_length": AudioLength,
    "words_per_second": WordsPerSecond,
    "non_speech_ratio": NonSpeechRatio,
}

__all__ = ["ASPECTS", "Aspect", "AudioLength", "BackgroundNoise", "NonSpeechRatio", "Partition", "ReferenceLength", "WordsPerSecond"]
