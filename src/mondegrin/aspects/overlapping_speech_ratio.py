from bisect import bisect_left
from typing import Literal

from mondegrin.aspects.base import Aspect, Partition
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class OverlappingSpeechRatio(Aspect):
    type: Literal["overlapping_speech_ratio"] = "overlapping_speech_ratio"
    title: str = "Overlapping speech"
    ends = ("Less overlap", "More overlap")
    requirements = [Requirement.OVERLAP]

    def group(self, records: list[Record]) -> Partition:
        labels = [f"{i}–{i + 10}%" for i in range(0, 100, 10)]
        cutoffs = [i / 100 for i in range(10, 100, 10)]
        groups: dict[str, list[Record]] = {label: [] for label in labels}
        for record in records:
            score = record.annotations.audio.overlapping_speech_ratio
            if score is None:
                raise ValueError(
                    f"Missing overlapping speech ratio for {record.audio} (line {record.line})"
                )
            groups[labels[bisect_left(cutoffs, score)]].append(record)
        return Partition(groups=groups)
