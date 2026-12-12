from collections.abc import Iterable
from typing import Literal

from mondegrin.aspects.quantile import QuantileAspect
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


def non_speech_fraction(
    total_samples: int, intervals: Iterable[tuple[int, int]]
) -> float:
    """Return the fraction outside the union of half-open speech intervals."""
    covered_until = 0
    speech_samples = 0
    for start, end in sorted(intervals):
        end = min(end, total_samples)
        speech_samples += max(0, end - max(covered_until, start))
        covered_until = max(covered_until, end)
    return (total_samples - speech_samples) / total_samples


class NonSpeechRatio(QuantileAspect):
    type: Literal["non_speech_ratio"] = "non_speech_ratio"
    title = "Non-speech ratio"
    description = (
        "Fraction of the recording outside detected speech (0 to 1), including audio "
        "before the first speech interval and after the last."
    )
    requirements = [Requirement.VAD]

    def measure(self, record: Record) -> float:
        activity = record.annotations.audio.speech_activity
        if activity is None:
            raise ValueError(
                f"Missing VAD annotation for {record.audio} (line {record.line})"
            )
        return non_speech_fraction(activity.total_samples, activity.intervals)
