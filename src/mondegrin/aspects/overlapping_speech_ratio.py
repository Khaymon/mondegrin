from typing import Literal

from mondegrin.aspects.quantile import QuantileAspect
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class OverlappingSpeechRatio(QuantileAspect):
    type: Literal["overlapping_speech_ratio"] = "overlapping_speech_ratio"
    title: str = "Overlapping speech ratio"
    unit = "fraction"
    ends = ("Less overlap", "More overlap")
    requirements = [Requirement.OVERLAP]

    def measure(self, record: Record) -> float:
        score = record.annotations.audio.overlapping_speech_ratio
        if score is None:
            raise ValueError(
                f"Missing overlapping speech ratio for {record.audio} (line {record.line})"
            )
        return score
