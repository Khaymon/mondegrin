from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mondegrin.analysis import Record
from mondegrin.aspects import Aspect, Partition
from mondegrin.audio import AudioFormat
from mondegrin.models.base import AudioModel, Resource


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


@dataclass
class FakeModel(AudioModel):
    input_format: AudioFormat
    device: Resource
    fields: frozenset[str]
    predict: Callable

    def annotate(self, samples):
        return self.predict(samples)
