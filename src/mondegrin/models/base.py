"""Contracts for audio and transcript annotation models."""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

import numpy as np
from boltons.fileutils import atomic_save
from pydantic import BaseModel, ConfigDict, Field, field_validator

from mondegrin.audio import AudioFormat, prepare_audio
from mondegrin.records import AudioAnnotations, TextAnnotations


class Resource(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"


class AudioModelInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    path: Path
    formats: set[AudioFormat] = Field(default_factory=set, exclude=True)
    prepared: dict[AudioFormat, np.ndarray] = Field(default_factory=dict, exclude=True)

    @field_validator("path")
    @classmethod
    def resolve_path(cls, path: Path) -> Path:
        return path.resolve()

    def prepare(self) -> None:
        missing = self.formats - self.prepared.keys()
        if missing:
            self.prepared.update(prepare_audio(self.path, missing))

    def samples_for(self, audio_format: AudioFormat) -> np.ndarray:
        if audio_format not in self.prepared:
            self.formats.add(audio_format)
            self.prepare()
        return self.prepared[audio_format]


class TextModelInput(BaseModel):
    target: str
    prediction: str


def weights_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Model[Input: BaseModel](ABC):
    version: ClassVar[str]
    fields: ClassVar[frozenset[str]]
    settings: dict | None = None
    annotation_type: type[AudioAnnotations | TextAnnotations]

    @abstractmethod
    def annotate(self, inputs: Input) -> dict[str, object]:
        """Compute the model's declared annotation fields."""

    def validate_result(self, result: dict) -> AudioAnnotations | TextAnnotations:
        if result.keys() != self.fields:
            raise ValueError(
                f"Expected annotation fields {self.fields}, got {result.keys()}"
            )
        return self.annotation_type.model_validate(result)

    @property
    def predictions_path(self) -> Path:
        return Path(f"{type(self).__name__}.json")

    def cache_parameters(self, inputs: Input) -> dict:
        return {
            "model": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": self.version,
            "settings": self.settings,
            "fields": sorted(self.fields),
            "inputs": inputs.model_dump(mode="json"),
        }

    def _load_predictions(self, path: Path, parameters: dict) -> dict | None:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entry, dict) or entry.get("parameters") != parameters:
                return None
            result = entry.get("predictions")
            if not isinstance(result, dict):
                return None
            self.validate_result(result)
            return result
        except (FileNotFoundError, ValueError):
            return None

    def _predict(self, inputs: Input) -> dict[str, object]:
        result = self.validate_result(self.annotate(inputs))
        return result.model_dump(mode="json", include=self.fields)

    def run(self, inputs: Input, *, cache_dir: Path | None = None) -> dict[str, object]:
        if cache_dir is None:
            return self._predict(inputs)

        path = cache_dir / self.predictions_path
        parameters = self.cache_parameters(inputs)
        cached = self._load_predictions(path, parameters)
        if cached is not None:
            return cached

        predictions = self._predict(inputs)
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_save(
            str(path), text_mode=True, part_file=f"{uuid4().hex}.part"
        ) as stream:
            json.dump({"parameters": parameters, "predictions": predictions}, stream)
        return predictions


class AudioModel(Model[AudioModelInput]):
    audio_format: ClassVar[AudioFormat]
    device: Resource
    annotation_type = AudioAnnotations

    def cache_parameters(self, inputs: AudioModelInput) -> dict:
        return {
            **super().cache_parameters(inputs),
            "audio_format": asdict(self.audio_format),
            "device": self.device,
        }


class TextModel(Model[TextModelInput]):
    annotation_type = TextAnnotations
