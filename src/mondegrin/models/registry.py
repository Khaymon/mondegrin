"""Compose lazy model execution for the requested report aspects."""

from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from functools import partial

from pydantic import BaseModel

from mondegrin.audio import AudioRecording
from mondegrin.models.base import (
    AudioModel,
    AudioModelInput,
    ModelSettings,
    TextModel,
    TextModelInput,
)
from mondegrin.models.cache import CachedModelWrapper, ModelCache
from mondegrin.models.dnsmos import DNSMOS, DNSMOSOutput, DNSMOSSettings
from mondegrin.models.ner_tagger import NERTagger, NERTaggerOutput, NERTaggerSettings
from mondegrin.models.overlap import (
    OverlapDetector,
    OverlapDetectorOutput,
    OverlapDetectorSettings,
)
from mondegrin.models.pool import InferenceTask
from mondegrin.models.vad import SileroVAD, SileroVADOutput, SileroVADSettings
from mondegrin.records import AudioAnnotations, Record, TextAnnotations


class Requirement(StrEnum):
    DNSMOS = "dnsmos"
    OVERLAP = "overlap"
    NER_TAGGER = "ner_tagger"
    VAD = "vad"


@dataclass(frozen=True)
class ModelSpec:
    model: type[AudioModel | TextModel]
    settings: type[ModelSettings]
    output: type[BaseModel]

    def task(self, name: str, cache: ModelCache) -> InferenceTask:
        settings = self.settings()
        wrapper = CachedModelWrapper(
            cache,
            name,
            self.model.version,
            settings.digest,
            partial(self.model, settings),
            self.output,
        )
        if issubclass(self.model, AudioModel):
            fmt = self.model.audio_format

            def run_audio(record: Record, audio: AudioRecording) -> BaseModel:
                return wrapper.run(
                    record.digest, lambda: AudioModelInput(audio.samples(fmt))
                )

            return InferenceTask("audio", run_audio)

        def run_text(record: Record, _audio: AudioRecording) -> BaseModel:
            return wrapper.run(
                record.digest,
                lambda: TextModelInput(record.reference, record.prediction),
            )

        return InferenceTask("text", run_text)


REGISTRY = {
    Requirement.NER_TAGGER: ModelSpec(NERTagger, NERTaggerSettings, NERTaggerOutput),
    Requirement.VAD: ModelSpec(SileroVAD, SileroVADSettings, SileroVADOutput),
    Requirement.DNSMOS: ModelSpec(DNSMOS, DNSMOSSettings, DNSMOSOutput),
    Requirement.OVERLAP: ModelSpec(
        OverlapDetector, OverlapDetectorSettings, OverlapDetectorOutput
    ),
}


def build_tasks(
    requirements: Collection[Requirement], cache: ModelCache
) -> list[InferenceTask]:
    audio_fields = set(AudioAnnotations.model_fields)
    text_fields = set(TextAnnotations.model_fields)
    tasks = []
    for requirement in dict.fromkeys(requirements):
        spec = REGISTRY[requirement]
        available = text_fields if issubclass(spec.model, TextModel) else audio_fields
        fields = spec.output.model_fields.keys()
        if not fields <= available:
            raise ValueError(
                f"Unknown or conflicting annotation fields: {fields - available}"
            )
        available.difference_update(fields)
        tasks.append(spec.task(requirement, cache))
    return tasks
