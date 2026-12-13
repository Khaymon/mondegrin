"""Local utterance-level audio quality using Microsoft's regular DNSMOS P.835."""

from pathlib import Path
from typing import ClassVar

import numpy as np
import onnxruntime as ort
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.audio import MONO_16K, AudioFormat
from mondegrin.models.base import AudioModel, AudioModelInput, Resource, weights_digest

WINDOW = 144_160
GPU_PROVIDER_NAME = "CUDAExecutionProvider"
CPU_PROVIDER_NAME = "CPUExecutionProvider"
GPU_PROVIDER = (
    GPU_PROVIDER_NAME,
    {
        "cudnn_conv_algo_search": "HEURISTIC",
        "use_tf32": "0",
    },
)


def _hop_count(sample_count: int) -> int:
    # Match dnsmos_local.py, including its rounding before the hop count.
    return int(sample_count // MONO_16K.rate - 9.01) + 1


class DNSMOSSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MONDEGRIN_DNSMOS_", populate_by_name=True
    )

    model_path: Path = Field(validation_alias="MONDEGRIN_DNSMOS_MODEL_PATH")
    device: Resource = Resource.AUTO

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


class DNSMOS(AudioModel):
    version: ClassVar[str] = "1"
    audio_format: ClassVar[AudioFormat] = MONO_16K
    fields: ClassVar[frozenset[str]] = frozenset(
        {"speech_quality_sig", "background_noise_bak", "overall_quality_ovrl"}
    )

    def __init__(self, settings: DNSMOSSettings | None = None):
        settings = settings or DNSMOSSettings()
        self.settings = {
            "path": str(settings.model_path.resolve()),
            "weights": weights_digest(settings.model_path),
            "device": settings.device,
        }
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        requested_device = settings.device
        providers = [CPU_PROVIDER_NAME]
        if (
            requested_device != Resource.CPU
            and GPU_PROVIDER_NAME in ort.get_available_providers()
        ):
            ort.preload_dlls(directory="")
            providers.insert(0, GPU_PROVIDER)
        self.session = ort.InferenceSession(
            str(settings.model_path), options, providers=providers
        )
        self.device = (
            Resource.GPU
            if GPU_PROVIDER_NAME in self.session.get_providers()
            else Resource.CPU
        )
        if requested_device == Resource.GPU and self.device != Resource.GPU:
            raise ValueError(
                "DNSMOS GPU is unavailable. Check the NVIDIA driver and install "
                "ONNX Runtime GPU in a separate environment (see README)."
            )

    def annotate(self, inputs: AudioModelInput) -> dict[str, object]:
        samples = inputs.samples_for(self.audio_format)
        if samples.ndim != 1 or not samples.size:
            raise ValueError("Expected nonempty mono audio samples")
        while len(samples) < WINDOW:
            samples = np.tile(samples, 2)

        hops = _hop_count(len(samples))
        windows = [self._score_window(samples, hop) for hop in range(hops)]
        sig, bak, ovrl = zip(*windows, strict=True)
        return {
            "speech_quality_sig": sum(sig) / hops,
            "background_noise_bak": sum(bak) / hops,
            "overall_quality_ovrl": sum(ovrl) / hops,
        }

    def _score_window(
        self, samples: np.ndarray, hop: int
    ) -> tuple[float, float, float]:
        start = hop * MONO_16K.rate
        window = samples[start : start + WINDOW]
        prediction = self.session.run(None, {"input_1": window[None, :]})
        sig, bak, ovrl = map(float, prediction[0][0])
        # Microsoft's regular P.835 calibration applies to each window before averaging.
        return (
            (-0.08397278 * sig + 1.22083953) * sig + 0.0052439,
            (-0.13166888 * bak + 1.60915514) * bak - 0.39604546,
            (-0.06766283 * ovrl + 1.11546468) * ovrl + 0.04602535,
        )
