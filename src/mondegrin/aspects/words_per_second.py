from typing import Literal

from mondegrin.aspects.audio_length import duration_seconds
from mondegrin.aspects.quantile import QuantileAspect
from mondegrin.records import Record


class WordsPerSecond(QuantileAspect):
    type: Literal["words_per_second"] = "words_per_second"
    title: str = "Words per second"
    unit = "words/s"
    ends = ("Slower", "Faster")

    def measure(self, record: Record) -> float:
        seconds = duration_seconds(record)
        if seconds == 0:
            raise ValueError(
                f"Zero-duration recording: {record.audio} (line {record.line})"
            )
        return float(record.length / seconds)
