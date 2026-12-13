from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Literal

from mondegrin.aspects import Aspect, Partition
from mondegrin.audio import MONO_16K
from mondegrin.models.base import AudioModel, ModelSettings
from mondegrin.models.registry import ModelSpec
from mondegrin.records import Record


def record(line, length, errors=0):
    return Record(
        line=line,
        audio=Path("clip.wav"),
        reference="yes",
        prediction="yes",
        length=length,
        errors=errors,
    )


class ByLine(Aspect):
    type: Literal["by_line"] = "by_line"
    title = "Lines <test>"

    def group(self, records):
        return Partition(
            rule="Line number modulo three",
            groups={
                f"Group {i}": [r for r in records if r.line % 3 == i] for i in range(3)
            },
        )


def audio_spec(
    output_type, predict: Callable, settings_type=ModelSettings
) -> ModelSpec:
    class FakeModel(AudioModel):
        version: ClassVar[str] = "1"
        audio_format = MONO_16K

        def __init__(self, settings):
            self.settings = settings

        def run(self, inputs):
            return output_type.model_validate(predict(inputs.samples))

    return ModelSpec(FakeModel, settings_type, output_type)
