from ..analysis import Record
from .quantile_length import QuantileLength


class ReferenceLength(QuantileLength):
    title = "Reference length"
    length_description = "L is the number of words in the reference transcript."

    def length(self, record: Record) -> int:
        return record.length
