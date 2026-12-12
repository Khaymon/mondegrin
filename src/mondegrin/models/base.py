"""Contract for independent audio annotation models."""

from abc import ABC, abstractmethod
from enum import StrEnum

import numpy as np

from mondegrin.audio import AudioFormat
from mondegrin.records import AudioAnnotations


class Resource(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"


class AudioModel(ABC):
    input_format: AudioFormat
    resource: Resource
    fields: frozenset[str]

    @abstractmethod
    def annotate(self, samples: np.ndarray) -> dict[str, object]:
        """Compute this model's declared annotation fields."""

    def run(self, samples: np.ndarray) -> dict[str, object]:
        result = self.annotate(samples)
        if result.keys() != self.fields:
            raise ValueError(
                f"Expected annotation fields {self.fields}, got {result.keys()}"
            )
        AudioAnnotations.model_validate(result)
        return result
