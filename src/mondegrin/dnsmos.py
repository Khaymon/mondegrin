"""Local utterance-level background quality using Microsoft's regular DNSMOS P.835."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
WINDOW = 144_160


class DNSMOS:
    def __init__(self):
        model = Path(__file__).with_name("models") / "sig_bak_ovr.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def score(self, audio: Path) -> float:
        frames, rate = sf.read(audio, dtype="float32", always_2d=True)
        if not len(frames):
            raise ValueError(f"Zero-duration recording: {audio}")
        samples = frames.mean(axis=1)
        if rate != SAMPLE_RATE:
            samples = resample_poly(samples, SAMPLE_RATE, rate)
        while len(samples) < WINDOW:
            samples = np.tile(samples, 2)

        # Match dnsmos_local.py, including its rounding before the hop count.
        hops = int(len(samples) // SAMPLE_RATE - 9.01) + 1
        scores = []
        for hop in range(hops):
            start = hop * SAMPLE_RATE
            window = samples[start:start + WINDOW]
            prediction = self.session.run(None, {"input_1": window[None, :]})
            raw = float(prediction[0][0, 1])
            scores.append((-0.13166888 * raw + 1.60915514) * raw - 0.39604546)
        return sum(scores) / len(scores)
