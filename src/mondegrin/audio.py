"""Decode audio once and prepare the sample formats requested by models."""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class AudioFormat:
    rate: int | None
    mono: bool


MONO_16K = AudioFormat(SAMPLE_RATE, True)


def prepare_audio(
    path: Path, formats: Collection[AudioFormat]
) -> dict[AudioFormat, np.ndarray]:
    try:
        frames, rate = sf.read(path, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, OSError) as exc:
        raise ValueError(f"Cannot read audio: {path} ({exc})") from exc
    if not len(frames):
        raise ValueError(f"Zero-duration recording: {path}")
    prepared = {}
    for fmt in dict.fromkeys(formats):
        samples = frames.mean(axis=1) if fmt.mono else frames
        if fmt.rate is not None and fmt.rate != rate:
            samples = resample_poly(samples, fmt.rate, rate, axis=0)
        samples.flags.writeable = False
        prepared[fmt] = samples
    return prepared
