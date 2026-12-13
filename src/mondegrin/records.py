import hashlib
import json
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt


class SpeechActivity(BaseModel):
    """Recording length and half-open speech intervals in 16 kHz samples."""

    total_samples: PositiveInt
    intervals: list[tuple[int, int]]


class AudioAnnotations(BaseModel):
    overlapping_speech_ratio: FiniteFloat | None = Field(default=None, ge=0, le=1)
    speech_quality_sig: FiniteFloat | None = None
    overall_quality_ovrl: FiniteFloat | None = None
    background_noise_bak: FiniteFloat | None = None
    speech_activity: SpeechActivity | None = None


class TagMention(BaseModel):
    label: str
    text: str
    correct: bool


class TextAnnotations(BaseModel):
    tag_mentions: list[TagMention] | None = None


class Annotations(BaseModel):
    audio: AudioAnnotations = Field(default_factory=AudioAnnotations)
    text: TextAnnotations = Field(default_factory=TextAnnotations)


class Record(BaseModel):
    line: PositiveInt
    audio: Path
    reference: str
    prediction: str
    length: PositiveInt
    errors: NonNegativeInt
    annotations: Annotations = Field(default_factory=Annotations)

    @cached_property
    def digest(self) -> str:
        payload = json.dumps(
            [str(self.audio.resolve()), self.reference, self.prediction],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()
