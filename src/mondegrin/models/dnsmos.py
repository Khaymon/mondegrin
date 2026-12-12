"""Local utterance-level audio quality using Microsoft's regular DNSMOS P.835."""

from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from scipy.signal import resample_poly

from mondegrin.audio import SAMPLE_RATE

WINDOW = 144_160
CUDA_PROVIDER_NAME = "CUDAExecutionProvider"
CPU_PROVIDER_NAME = "CPUExecutionProvider"
CUDA_PROVIDER = (
    CUDA_PROVIDER_NAME,
    {
        "cudnn_conv_algo_search": "HEURISTIC",
        "use_tf32": "0",
    },
)


def _hop_count(sample_count: int) -> int:
    # Match dnsmos_local.py, including its rounding before the hop count.
    return int(sample_count // SAMPLE_RATE - 9.01) + 1


class DNSMOSScores(NamedTuple):
    sig: float
    bak: float
    ovrl: float


class DNSMOSSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MONDEGRIN_DNSMOS_", populate_by_name=True
    )

    model_path: Path = Field(validation_alias="MONDEGRIN_DNSMOS_MODEL_PATH")
    device: Literal["auto", "cpu", "cuda"] = "auto"

    @field_validator("model_path")
    @classmethod
    def validate_model_path(cls, path: Path) -> Path:
        model = path.expanduser()
        if not model.is_file():
            raise FileNotFoundError(f"Missing DNSMOS weights: {model}")
        return model

    @field_validator("device", mode="before")
    @classmethod
    def normalize_device(cls, value):
        return value.lower() if isinstance(value, str) else value


class DNSMOS:
    def __init__(self, settings: DNSMOSSettings | None = None):
        settings = settings or DNSMOSSettings()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        device = settings.device
        providers = [CPU_PROVIDER_NAME]
        if device != "cpu" and CUDA_PROVIDER_NAME in ort.get_available_providers():
            ort.preload_dlls(directory="")
            providers.insert(0, CUDA_PROVIDER)
        self.session = ort.InferenceSession(
            str(settings.model_path), options, providers=providers
        )
        if device == "cuda" and CUDA_PROVIDER_NAME not in self.session.get_providers():
            raise ValueError(
                "DNSMOS CUDA is unavailable. Check the NVIDIA driver and install "
                "ONNX Runtime GPU in a separate environment (see README)."
            )

    def score(self, audio: Path) -> DNSMOSScores:
        frames, rate = sf.read(audio, dtype="float32", always_2d=True)
        if not len(frames):
            raise ValueError(f"Zero-duration recording: {audio}")
        samples = frames.mean(axis=1)
        if rate != SAMPLE_RATE:
            samples = resample_poly(samples, SAMPLE_RATE, rate)
        while len(samples) < WINDOW:
            samples = np.tile(samples, 2)

        hops = _hop_count(len(samples))
        windows = [self._score_window(samples, hop) for hop in range(hops)]
        return DNSMOSScores(
            *(sum(values) / hops for values in zip(*windows, strict=True))
        )

    def _score_window(self, samples: np.ndarray, hop: int) -> DNSMOSScores:
        start = hop * SAMPLE_RATE
        window = samples[start : start + WINDOW]
        prediction = self.session.run(None, {"input_1": window[None, :]})
        sig, bak, ovrl = map(float, prediction[0][0])
        # Microsoft's regular P.835 calibration applies to each window before averaging.
        return DNSMOSScores(
            sig=(-0.08397278 * sig + 1.22083953) * sig + 0.0052439,
            bak=(-0.13166888 * bak + 1.60915514) * bak - 0.39604546,
            ovrl=(-0.06766283 * ovrl + 1.11546468) * ovrl + 0.04602535,
        )
