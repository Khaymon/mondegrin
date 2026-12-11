import soundfile as sf

from ..analysis import Record
from .quantile_length import QuantileLength


class AudioLength(QuantileLength):
    title = "Audio length"
    length_description = "L is the duration of the recording in seconds."

    def length(self, record: Record) -> float:
        try:
            return sf.info(record.audio).duration
        except (sf.LibsndfileError, OSError) as exc:
            raise ValueError(f"Cannot read audio duration for {record.audio} (line {record.line}): {exc}") from exc
