from ..analysis import Record
from .audio_length import duration_seconds
from .quantile import QuantileAspect


class WordsPerSecond(QuantileAspect):
    title = "Words per second"
    symbol = "R"
    description = "R is the number of reference words per second of audio, including pauses."

    def measure(self, record: Record) -> float:
        seconds = duration_seconds(record)
        if seconds == 0:
            raise ValueError(f"Zero-duration recording: {record.audio} (line {record.line})")
        return float(record.length / seconds)
