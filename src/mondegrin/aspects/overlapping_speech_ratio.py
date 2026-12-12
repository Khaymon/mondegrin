from typing import Literal

from pydantic import Field

from mondegrin.aspects.quantile import QuantileAspect, Quantiles
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class OverlappingSpeechRatio(QuantileAspect):
    type: Literal["overlapping_speech_ratio"] = "overlapping_speech_ratio"
    title = "Overlapping speech ratio"
    description = "Fraction of the full recording with at least two detected speakers active (0 to 1)."
    quantiles: Quantiles = Field(default_factory=lambda: [0.8], min_length=1)
    requirements = [Requirement.OVERLAP]

    def measure(self, record: Record) -> float:
        score = record.annotations.audio.overlapping_speech_ratio
        if score is None:
            raise ValueError(
                f"Missing overlapping speech ratio for {record.audio} (line {record.line})"
            )
        return score
