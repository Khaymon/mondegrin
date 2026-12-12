"""Select annotation models by the requirements of active report aspects."""

from collections.abc import Callable, Collection
from enum import StrEnum

from mondegrin.models.base import AudioModel, TextModel
from mondegrin.models.dnsmos import DNSMOS
from mondegrin.models.english_names import EnglishNameTagger
from mondegrin.models.vad import SileroVAD
from mondegrin.records import AudioAnnotations, TextAnnotations


class Requirement(StrEnum):
    DNSMOS = "dnsmos"
    ENGLISH_NAMES = "english_names"
    VAD = "vad"


REGISTRY: dict[Requirement, Callable[[], AudioModel | TextModel]] = {
    Requirement.ENGLISH_NAMES: EnglishNameTagger,
    Requirement.VAD: SileroVAD,
    Requirement.DNSMOS: DNSMOS,
}


def build_models(requirements: Collection[Requirement]) -> list[AudioModel | TextModel]:
    audio_fields = set(AudioAnnotations.model_fields)
    text_fields = set(TextAnnotations.model_fields)
    models = []
    for requirement in dict.fromkeys(requirements):
        model = REGISTRY[requirement]()
        available = text_fields if isinstance(model, TextModel) else audio_fields
        if not model.fields <= available:
            raise ValueError(
                f"Unknown or conflicting annotation fields: {model.fields - available}"
            )
        available.difference_update(model.fields)
        models.append(model)
    return models
