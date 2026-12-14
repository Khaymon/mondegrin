from typing import Literal

from mondegrin.aspects.quantile import QuantileAspect
from mondegrin.records import Record


class ReferenceLength(QuantileAspect):
    type: Literal["reference_length"] = "reference_length"
    title: str = "Reference length"
    unit = "words"
    ends = ("Fewer words", "More words")

    def measure(self, record: Record) -> int:
        return record.length
