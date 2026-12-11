import soundfile as sf

from ..analysis import Record
from .quantile import QuantileAspect


def duration_seconds(record: Record) -> float:
    try:
        return sf.info(record.audio).duration
    except (sf.LibsndfileError, OSError) as exc:
        raise ValueError(f"Cannot read audio duration for {record.audio} (line {record.line}): {exc}") from exc


class AudioLength(QuantileAspect):
    title = "Audio length"
    description = "L is the duration of the recording in seconds."

    def measure(self, record: Record) -> float:
        return duration_seconds(record)
