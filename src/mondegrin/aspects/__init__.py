"""Recording aspects available to the analysis CLI."""

from .audio_length import AudioLength
from .base import Aspect, Partition
from .reference_length import ReferenceLength

ASPECTS: dict[str, type[Aspect]] = {
    "reference_length": ReferenceLength,
    "audio_length": AudioLength,
}

__all__ = ["ASPECTS", "Aspect", "AudioLength", "Partition", "ReferenceLength"]
