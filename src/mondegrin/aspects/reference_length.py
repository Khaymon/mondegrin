from typing import Literal

from mondegrin.analysis import Record
from mondegrin.aspects.quantile import QuantileAspect


class ReferenceLength(QuantileAspect):
    type: Literal["reference_length"] = "reference_length"
    title = "Reference length"
    description = "Reference length is measured in words."

    def measure(self, record: Record) -> int:
        return record.length
