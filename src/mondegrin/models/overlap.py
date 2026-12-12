"""Measure simultaneous speech using the pyannote segmentation-3.0 ONNX export."""

from os import environ
from pathlib import Path

import numpy as np
import onnxruntime as ort

from mondegrin.audio import MONO_16K
from mondegrin.models.base import AudioModel, Resource

WINDOW = 10 * MONO_16K.rate
FRAME_STEP = 270
# The first receptive field covers samples 0..990, centered on sample 495.
FIRST_BOUNDARY = 495 + FRAME_STEP // 2
FRAME_COUNT = 1 + (WINDOW - 991) // FRAME_STEP


class OverlapDetector(AudioModel):
    input_format = MONO_16K
    device = Resource.CPU
    fields = frozenset({"overlapping_speech_ratio"})

    def __init__(self):
        setting = environ.get("MONDEGRIN_OVERLAP_MODEL_PATH")
        if not setting or not Path(setting).expanduser().is_file():
            raise ValueError(
                "Set MONDEGRIN_OVERLAP_MODEL_PATH to the local segmentation ONNX file"
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(Path(setting).expanduser()), options, providers=["CPUExecutionProvider"]
        )

    def annotate(self, samples: np.ndarray) -> dict[str, object]:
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
        return {"overlapping_speech_ratio": overlap / len(samples)}
