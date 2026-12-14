"""Contracts for model configuration and inference."""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

import numpy as np
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

from mondegrin.audio import AudioFormat


class Resource(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(frozen=True)

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class AudioModelInput:
    samples: np.ndarray


@dataclass(frozen=True, slots=True)
class TextModelInput:
    reference: str
    prediction: str


class Model[Input, Output: BaseModel](ABC):
    max_concurrency: ClassVar[int] = 1
    version: ClassVar[str]
    settings_type: ClassVar[type[ModelSettings]]
    output_type: ClassVar[type[BaseModel]]

    @abstractmethod
    def run(self, inputs: Input) -> Output:
        """Compute predictions for one recording."""


class AudioModel[Output: BaseModel](Model[AudioModelInput, Output]):
    audio_format: ClassVar[AudioFormat]


class TextModel[Output: BaseModel](Model[TextModelInput, Output]):
    pass
