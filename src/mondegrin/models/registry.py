"""Model requirements and their independent annotation adapters."""

from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np

from mondegrin.audio import MONO_16K, AudioFormat
from mondegrin.models.dnsmos import CUDA_PROVIDER_NAME, DNSMOS
from mondegrin.models.vad import SileroVAD
from mondegrin.records import Record


class Requirement(StrEnum):
    DNSMOS = "dnsmos"
    VAD = "vad"


@dataclass(frozen=True)
class Adapter:
    input_format: AudioFormat
    resource: Literal["cpu", "gpu"]
    fields: frozenset[str]
    annotate: Callable[[np.ndarray], dict[str, object]]

    def run(self, samples: np.ndarray) -> dict[str, object]:
        result = self.annotate(samples)
        if result.keys() != self.fields:
            raise ValueError(
                f"Expected annotation fields {self.fields}, got {result.keys()}"
            )
        return result


def _vad() -> Adapter:
    model = SileroVAD()
    return Adapter(
        MONO_16K,
        "cpu",
        frozenset({"speech_activity"}),
        lambda samples: {"speech_activity": model.detect_samples(samples)},
    )


def _dnsmos() -> Adapter:
    model = DNSMOS()

    def annotate(samples: np.ndarray) -> dict[str, object]:
        scores = model.score_samples(samples)
        return dict(
            speech_quality_sig=scores.sig,
            background_noise_bak=scores.bak,
            overall_quality_ovrl=scores.ovrl,
        )

    return Adapter(
        MONO_16K,
        "gpu" if CUDA_PROVIDER_NAME in model.session.get_providers() else "cpu",
        frozenset(
            {"speech_quality_sig", "background_noise_bak", "overall_quality_ovrl"}
        ),
        annotate,
    )


REGISTRY = {Requirement.VAD: _vad, Requirement.DNSMOS: _dnsmos}


def build_adapters(requirements: Collection[Requirement]) -> list[Adapter]:
    available = {
        name for name, field in Record.model_fields.items() if not field.is_required()
    }
    adapters = []
    for requirement in dict.fromkeys(requirements):
        adapter = REGISTRY[requirement]()
        if not adapter.fields <= available:
            raise ValueError(
                f"Unknown or conflicting annotation fields: {adapter.fields - available}"
            )
        available.difference_update(adapter.fields)
        adapters.append(adapter)
    return adapters
