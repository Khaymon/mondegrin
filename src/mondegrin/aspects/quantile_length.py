import math
from abc import abstractmethod
from bisect import bisect_left
from decimal import Decimal
from itertools import pairwise
from typing import Annotated, ClassVar

from pydantic import Field, field_validator

from ..analysis import Record
from .base import Aspect, Partition


class QuantileLength(Aspect):
    length_description: ClassVar[str]
    quantiles: list[Annotated[float, Field(gt=0, lt=1)]] = Field(
        default_factory=lambda: [0.25], min_length=1
    )

    @field_validator("quantiles")
    @classmethod
    def check_order(cls, quantiles: list[float]) -> list[float]:
        if any(a >= b for a, b in pairwise(quantiles)):
            raise ValueError("Quantiles must be in strictly increasing order.")
        return quantiles

    @abstractmethod
    def length(self, record: Record) -> float:
        """Measure one recording in the units given by length_description."""

    def group(self, records: list[Record]) -> Partition:
        boundaries = [f"Q({q})" for q in self.quantiles]
        labels = [f"L ≤ {boundaries[0]}"]
        labels.extend(f"{low} < L ≤ {high}" for low, high in pairwise(boundaries))
        labels.append(f"L > {boundaries[-1]}")
        groups = {label: [] for label in labels}
        if not records:
            return Partition(rule="No recordings available to calculate length quantiles.", groups=groups)

        lengths = [self.length(record) for record in records]
        ordered = sorted(lengths)
        ranks = [math.ceil(Decimal(str(q)) * len(lengths)) for q in self.quantiles]
        cutoffs = [ordered[rank - 1] for rank in ranks]
        for record, length in zip(records, lengths):
            group_index = bisect_left(cutoffs, length)
            groups[labels[group_index]].append(record)

        thresholds = ", ".join(f"{name} = {n}" for name, n in zip(boundaries, cutoffs))
        return Partition(rule=f"{self.length_description} {thresholds}.", groups=groups)
