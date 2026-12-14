"""Compose lazy model execution for the requested report aspects."""

from collections.abc import Collection
from enum import StrEnum
from functools import partial

from pydantic import BaseModel

from mondegrin.audio import AudioProvider
from mondegrin.models.base import (
    AudioModel,
    AudioModelInput,
    TextModel,
    TextModelInput,
)
from mondegrin.models.cache import CachedModelWrapper, ModelCache
from mondegrin.models.dnsmos import DNSMOS
from mondegrin.models.ner_tagger import NERTagger
from mondegrin.models.overlap import OverlapDetector
from mondegrin.models.pool import InferenceTask
from mondegrin.models.vad import SileroVAD
from mondegrin.records import AudioAnnotations, Record, TextAnnotations


class Requirement(StrEnum):
    DNSMOS = "dnsmos"
    OVERLAP = "overlap"
    NER_TAGGER = "ner_tagger"
    VAD = "vad"


REGISTRY: dict[Requirement, type[AudioModel | TextModel]] = {
    Requirement.NER_TAGGER: NERTagger,
    Requirement.VAD: SileroVAD,
    Requirement.DNSMOS: DNSMOS,
    Requirement.OVERLAP: OverlapDetector,
}


def _build_task(
    name: Requirement, model: type[AudioModel | TextModel], cache: ModelCache
) -> InferenceTask:
    settings = model.settings_type()
    wrapper = CachedModelWrapper(
        cache,
        name,
        model.version,
        settings.digest,
        partial(model, settings),
        model.output_type,
    )
    if issubclass(model, AudioModel):
        fmt = model.audio_format

        def run_audio(record: Record, audio: AudioProvider) -> BaseModel:
            return wrapper.run(
                record.digest, lambda: AudioModelInput(audio.samples(fmt))
            )

        return InferenceTask("audio", run_audio, model.max_concurrency)

    def run_text(record: Record, _audio: AudioProvider) -> BaseModel:
        return wrapper.run(
            record.digest,
            lambda: TextModelInput(record.reference, record.prediction),
        )

    return InferenceTask("text", run_text, model.max_concurrency)


def build_tasks(
    requirements: Collection[Requirement], cache: ModelCache
) -> list[InferenceTask]:
    audio_fields = set(AudioAnnotations.model_fields)
    text_fields = set(TextAnnotations.model_fields)
    tasks = []
    for requirement in dict.fromkeys(requirements):
        model = REGISTRY[requirement]
        available = text_fields if issubclass(model, TextModel) else audio_fields
        fields = model.output_type.model_fields.keys()
        if not fields <= available:
            raise ValueError(
                f"Unknown or conflicting annotation fields: {fields - available}"
            )
        available.difference_update(fields)
        tasks.append(_build_task(requirement, model, cache))
    return tasks
