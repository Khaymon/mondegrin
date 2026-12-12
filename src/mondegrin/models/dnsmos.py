"""Local utterance-level background quality using Microsoft's regular DNSMOS P.835."""

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from mondegrin.audio import SAMPLE_RATE

WINDOW = 144_160


def _calibrate_bak(raw: float) -> float:
    # Microsoft's dnsmos_local.py uses this polynomial to map each window's
    # raw BAK output to the P.835 listener rating scale for the regular model.
    return (-0.13166888 * raw + 1.60915514) * raw - 0.39604546


class DNSMOS:
    def __init__(self):
        path = os.getenv("MONDEGRIN_DNSMOS_MODEL_PATH")
        if not path:
            raise ValueError(
                "Set MONDEGRIN_DNSMOS_MODEL_PATH to the sig_bak_ovr.onnx file."
            )
        model = Path(path).expanduser()
        if not model.is_file():
            raise FileNotFoundError(f"Missing DNSMOS weights: {model}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        device = os.getenv("MONDEGRIN_DNSMOS_DEVICE", "auto").lower()
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("MONDEGRIN_DNSMOS_DEVICE must be auto, cpu or cuda.")
        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            ort.preload_dlls(directory="")
            providers.insert(
                0,
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "use_tf32": "0",
                    },
                ),
            )
        self.session = ort.InferenceSession(str(model), options, providers=providers)
        if (
            device == "cuda"
            and "CUDAExecutionProvider" not in self.session.get_providers()
        ):
            raise ValueError(
                "DNSMOS CUDA is unavailable. Check the NVIDIA driver and install "
                "the cuda extra in a separate environment (see README)."
            )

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
            window = samples[start : start + WINDOW]
            prediction = self.session.run(None, {"input_1": window[None, :]})
            raw = float(prediction[0][0, 1])
            scores.append(_calibrate_bak(raw))
        return sum(scores) / len(scores)
