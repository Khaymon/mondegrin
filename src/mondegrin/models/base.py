"""Contracts for audio and transcript annotation models."""

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

import numpy as np
from boltons.fileutils import atomic_save

from mondegrin.audio import AudioFormat
from mondegrin.records import AudioAnnotations, TextAnnotations


class Resource(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"


def weights_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Model(ABC):
    version: ClassVar[str]
    fields: ClassVar[frozenset[str]]
    settings: dict | None = None
    annotation_type: type[AudioAnnotations | TextAnnotations]

    def validate_result(self, result: dict) -> dict:
        if result.keys() != self.fields:
            raise ValueError(
                f"Expected annotation fields {self.fields}, got {result.keys()}"
            )
        self.annotation_type.model_validate(result)
        return result

    @property
    def predictions_path(self) -> Path:
        return Path(f"{type(self).__name__}.json")

    def cached(self, directory: Path, inputs: dict, run: Callable[[], dict]) -> dict:
        path = directory / self.predictions_path
        parameters = {
            "model": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": self.version,
            "settings": self.settings,
            "fields": sorted(self.fields),
            "inputs": inputs,
        }
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(entry, dict) and entry.get("parameters") == parameters:
                result = entry.get("predictions")
                if isinstance(result, dict) and result.keys() == self.fields:
                    return self.validate_result(result)
        except (FileNotFoundError, ValueError):
            pass

        result = run()
        predictions = self.annotation_type.model_validate(result).model_dump(
            mode="json", include=self.fields
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_save(
            str(path), text_mode=True, part_file=f"{uuid4().hex}.part"
        ) as stream:
            json.dump({"parameters": parameters, "predictions": predictions}, stream)
        return predictions


class AudioModel(Model):
    audio_format: ClassVar[AudioFormat]
    device: Resource
    annotation_type = AudioAnnotations

    def run_cached(self, directory: Path, samples: np.ndarray) -> dict:
        inputs = {
            "format": asdict(self.audio_format),
            "device": self.device,
            "shape": list(samples.shape),
            "dtype": samples.dtype.str,
            "sha256": hashlib.sha256(np.ascontiguousarray(samples)).hexdigest(),
        }
        return self.cached(directory, inputs, lambda: self.run(samples))

    @abstractmethod
    def annotate(self, samples: np.ndarray) -> dict[str, object]:
        """Compute this model's declared annotation fields."""

    def run(self, samples: np.ndarray) -> dict[str, object]:
        result = self.annotate(samples)
        return self.validate_result(result)


class TextModel(Model):
    annotation_type = TextAnnotations

    def run_cached(self, directory: Path, target: str, prediction: str) -> dict:
        inputs = {"target": target, "prediction": prediction}
        return self.cached(directory, inputs, lambda: self.run(target, prediction))

    @abstractmethod
    def annotate(self, target: str, prediction: str) -> dict[str, object]:
        """Compute annotations for one original transcript pair."""

    def run(self, target: str, prediction: str) -> dict[str, object]:
        result = self.annotate(target, prediction)
        return self.validate_result(result)
