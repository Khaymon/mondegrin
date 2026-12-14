"""Measure simultaneous speech using the pyannote segmentation-3.0 ONNX export."""

from pathlib import Path
from typing import ClassVar

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field, FiniteFloat, field_validator
from pydantic_settings import SettingsConfigDict

from mondegrin.audio import MONO_16K, AudioFormat
from mondegrin.models.base import AudioModel, AudioModelInput, ModelSettings, Resource

WINDOW = 10 * MONO_16K.rate
FRAME_STEP = 270
# The first receptive field covers samples 0..990, centered on sample 495.
FIRST_BOUNDARY = 495 + FRAME_STEP // 2
FRAME_COUNT = 1 + (WINDOW - 991) // FRAME_STEP


class OverlapDetectorSettings(ModelSettings):
    model_config = SettingsConfigDict(
        env_prefix="MONDEGRIN_OVERLAP_", populate_by_name=True
    )

    model_path: Path = Field(validation_alias="MONDEGRIN_OVERLAP_MODEL_PATH")

    @field_validator("model_path")
    @classmethod
    def validate_model_path(cls, path: Path) -> Path:
        model = path.expanduser()
        if not model.is_file():
            raise ValueError(
                "Set MONDEGRIN_OVERLAP_MODEL_PATH to the local segmentation ONNX file"
            )
        return model


class OverlapDetectorOutput(BaseModel):
    overlapping_speech_ratio: FiniteFloat = Field(ge=0, le=1)


class OverlapDetector(AudioModel[OverlapDetectorOutput]):
    # Each call owns its waveform and shares only the CPU inference session.
    max_concurrency = 2
    version: ClassVar[str] = "1"
    settings_type = OverlapDetectorSettings
    output_type = OverlapDetectorOutput
    audio_format: ClassVar[AudioFormat] = MONO_16K
    device = Resource.CPU

    def __init__(self, settings: OverlapDetectorSettings | None = None):
        settings = settings or self.settings_type()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(settings.model_path), options, providers=["CPUExecutionProvider"]
        )

    def run(self, inputs: AudioModelInput) -> OverlapDetectorOutput:
        samples = inputs.samples
        if samples.ndim != 1 or not samples.size:
            raise ValueError("Expected nonempty mono audio samples")
        overlap = 0
        boundaries = FIRST_BOUNDARY + FRAME_STEP * np.arange(FRAME_COUNT - 1)
        for start in range(0, len(samples), WINDOW):
            chunk = samples[start : start + WINDOW]
            waveform = np.zeros((1, 1, WINDOW), dtype=np.float32)
            waveform[0, 0, : len(chunk)] = chunk
            (logits,) = self.session.run(["logits"], {"input_values": waveform})
            if logits.shape != (1, FRAME_COUNT, 7) or not np.isfinite(logits).all():
                raise ValueError("Unexpected pyannote segmentation scores")
            pairs = logits[0].argmax(axis=1) >= 4
            ends = np.minimum(boundaries, len(chunk))
            widths = np.diff(ends, prepend=0, append=len(chunk))
            overlap += int(widths[pairs].sum())
        return OverlapDetectorOutput(overlapping_speech_ratio=overlap / len(samples))
