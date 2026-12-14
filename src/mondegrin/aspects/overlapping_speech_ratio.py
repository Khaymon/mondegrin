from typing import Literal

from mondegrin.aspects.base import DetectionAspect
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class OverlappingSpeechRatio(DetectionAspect):
    type: Literal["overlapping_speech_ratio"] = "overlapping_speech_ratio"
    title: str = "Overlapping speech"
    requirements = [Requirement.OVERLAP]

    def detected(self, record: Record) -> bool:
        score = record.annotations.audio.overlapping_speech_ratio
        if score is None:
            raise ValueError(
                f"Missing overlapping speech ratio for {record.audio} (line {record.line})"
            )
        return score > 0
