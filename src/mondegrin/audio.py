"""Decode audio once and prepare the sample formats requested by models."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass(frozen=True)
class AudioFormat:
    rate: int | None
    mono: bool


MONO_16K = AudioFormat(rate=16_000, mono=True)


class AudioRecording:
    """Share decoded audio and derived formats for the lifetime of one row."""

    def __init__(self, path: Path):
        self.path = path
        self._prepared: dict[AudioFormat, np.ndarray] = {}

    @cached_property
    def _decoded(self) -> tuple[np.ndarray, int]:
        try:
            frames, rate = sf.read(self.path, dtype="float32", always_2d=True)
        except (sf.LibsndfileError, OSError) as exc:
            raise ValueError(f"Cannot read audio: {self.path} ({exc})") from exc
        if not len(frames):
            raise ValueError(f"Zero-duration recording: {self.path}")
        return frames, rate

    def samples(self, fmt: AudioFormat) -> np.ndarray:
        if fmt not in self._prepared:
            frames, rate = self._decoded
            samples = frames.mean(axis=1) if fmt.mono else frames
            if fmt.rate is not None and fmt.rate != rate:
                samples = resample_poly(samples, fmt.rate, rate, axis=0)
            samples.flags.writeable = False
            self._prepared[fmt] = samples
        return self._prepared[fmt]
