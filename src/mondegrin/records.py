from pathlib import Path

from pydantic import BaseModel, FiniteFloat, NonNegativeInt, PositiveInt


class SpeechActivity(BaseModel):
    """Recording length and half-open speech intervals in 16 kHz samples."""

    total_samples: PositiveInt
    intervals: list[tuple[int, int]]


class AudioAnnotations(BaseModel):
    speech_quality_sig: FiniteFloat | None = None
    overall_quality_ovrl: FiniteFloat | None = None
    background_noise_bak: FiniteFloat | None = None
    speech_activity: SpeechActivity | None = None


class Record(AudioAnnotations):
    line: PositiveInt
    audio: Path
    reference: str
    prediction: str
    length: PositiveInt
    errors: NonNegativeInt
