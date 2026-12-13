from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Literal

from mondegrin.aspects import Aspect, Partition
from mondegrin.audio import AudioFormat
from mondegrin.models.base import AudioModel, Resource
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


def fake_model(
    sample_format: AudioFormat,
    device: Resource,
    output_fields: frozenset[str],
    predict: Callable,
) -> AudioModel:
    class FakeModel(AudioModel):
        version: ClassVar[str] = "1"
        audio_format: ClassVar[AudioFormat] = sample_format
        fields: ClassVar[frozenset[str]] = output_fields

        def annotate(self, inputs):
            return predict(inputs.samples_for(self.audio_format))

    model = FakeModel()
    model.device = device
    return model
