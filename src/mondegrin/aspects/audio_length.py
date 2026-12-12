from fractions import Fraction
from typing import Literal

import soundfile as sf

from mondegrin.analysis import Record
from mondegrin.aspects.quantile import QuantileAspect


def duration_seconds(record: Record) -> Fraction:
    try:
        info = sf.info(record.audio)
        return Fraction(info.frames, info.samplerate)
    except (sf.LibsndfileError, OSError) as exc:
        raise ValueError(
            f"Cannot read audio duration for {record.audio} (line {record.line}): {exc}"
        ) from exc


class AudioLength(QuantileAspect):
    type: Literal["audio_length"] = "audio_length"
    title = "Audio length"
    description = "Audio duration is measured in seconds."

    def measure(self, record: Record) -> float:
        return float(duration_seconds(record))
