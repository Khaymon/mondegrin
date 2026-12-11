from pathlib import Path

from pydantic import BaseModel, PositiveInt


class SpeechActivity(BaseModel):
    """Recording length and half-open speech intervals in 16 kHz samples."""

    total_samples: PositiveInt
    intervals: list[tuple[int, int]]


class Record(BaseModel):
    line: int
    audio: Path
    reference: str
    prediction: str
    length: int
    errors: int
    background_noise_bak: float | None = None
    speech_activity: SpeechActivity | None = None
