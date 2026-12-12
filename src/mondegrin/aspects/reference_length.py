from mondegrin.analysis import Record
from mondegrin.aspects.quantile import QuantileAspect


class ReferenceLength(QuantileAspect):
    title = "Reference length"
    description = "Reference length is measured in words."

    def measure(self, record: Record) -> int:
        return record.length
