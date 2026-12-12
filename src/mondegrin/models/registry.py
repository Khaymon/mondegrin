"""Select audio models by the requirements of active report aspects."""

from collections.abc import Callable, Collection
from enum import StrEnum

from mondegrin.models.base import AudioModel
from mondegrin.models.dnsmos import DNSMOS
from mondegrin.models.vad import SileroVAD
from mondegrin.records import AudioAnnotations


class Requirement(StrEnum):
    DNSMOS = "dnsmos"
    VAD = "vad"


REGISTRY: dict[Requirement, Callable[[], AudioModel]] = {
    Requirement.VAD: SileroVAD,
    Requirement.DNSMOS: DNSMOS,
}


def build_models(requirements: Collection[Requirement]) -> list[AudioModel]:
    available = set(AudioAnnotations.model_fields)
    models = []
    for requirement in dict.fromkeys(requirements):
        model = REGISTRY[requirement]()
        if not model.fields <= available:
            raise ValueError(
                f"Unknown or conflicting annotation fields: {model.fields - available}"
            )
        available.difference_update(model.fields)
        models.append(model)
    return models
