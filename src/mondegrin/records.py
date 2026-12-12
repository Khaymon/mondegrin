from pathlib import Path

from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt


class SpeechActivity(BaseModel):
    """Recording length and half-open speech intervals in 16 kHz samples."""

    total_samples: PositiveInt
    intervals: list[tuple[int, int]]


class AudioAnnotations(BaseModel):
    speech_quality_sig: FiniteFloat | None = None
    overall_quality_ovrl: FiniteFloat | None = None
    background_noise_bak: FiniteFloat | None = None
    speech_activity: SpeechActivity | None = None


class NameMention(BaseModel):
    text: str
    correct: bool


class TextAnnotations(BaseModel):
    name_mentions: list[NameMention] | None = None


class Record(BaseModel):
    text_annotations: TextAnnotations = Field(default_factory=TextAnnotations)
    line: PositiveInt
    audio: Path
    reference: str
    prediction: str
    length: PositiveInt
    errors: NonNegativeInt
    annotations: AudioAnnotations = Field(default_factory=AudioAnnotations)
