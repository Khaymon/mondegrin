from ..analysis import Record
from .quantile import QuantileAspect


class ReferenceLength(QuantileAspect):
    title = "Reference length"
    description = "L is the number of words in the reference transcript."

    def measure(self, record: Record) -> int:
        return record.length
