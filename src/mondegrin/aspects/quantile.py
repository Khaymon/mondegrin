import math
from abc import abstractmethod
from bisect import bisect_left
from decimal import Decimal
from itertools import pairwise
from typing import Annotated, ClassVar

from pydantic import Field, field_validator

from mondegrin.aspects.base import Aspect, BucketRange, Partition
from mondegrin.records import Record

Quantiles = list[Annotated[float, Field(gt=0, lt=1)]]


class CorpusQuantileAspect(Aspect):
    unit: ClassVar[str]
    quantiles: Quantiles = Field(
        default_factory=lambda: [i / 10 for i in range(1, 10)], min_length=1
    )

    @field_validator("quantiles")
    @classmethod
    def check_order(cls, quantiles: list[float]) -> list[float]:
        if any(a >= b for a, b in pairwise(quantiles)):
            raise ValueError("Quantiles must be in strictly increasing order.")
        return quantiles

    @abstractmethod
    def measures(self, records: list[Record]) -> list[float]:
        """Return one measurement per input record in the same order."""

    def group(self, records: list[Record]) -> Partition:
        edges = [0, *self.quantiles, 1]
        labels = [
            f"{'[' if a == 0 else '('}Q({a}), Q({b})]" for a, b in pairwise(edges)
        ]
        groups = {label: [] for label in labels}
        bounds = [None] * len(edges)
        if records:
            values = self.measures(records)
            ordered = sorted(values)
            ranks = [math.ceil(Decimal(str(q)) * len(values)) for q in self.quantiles]
            cutoffs = [ordered[rank - 1] for rank in ranks]
            bounds = [ordered[0], *cutoffs, ordered[-1]]
            for record, value in zip(records, values, strict=True):
                groups[labels[bisect_left(cutoffs, value)]].append(record)

        ranges = [
            BucketRange(q0=a, q1=b, low=low, high=high, unit=self.unit)
            for (a, b), (low, high) in zip(
                pairwise(edges), pairwise(bounds), strict=True
            )
        ]
        return Partition(groups=groups, ranges=ranges)


class QuantileAspect(CorpusQuantileAspect):
    @abstractmethod
    def measure(self, record: Record) -> float:
        """Measure one recording in the declared units."""

    def measures(self, records: list[Record]) -> list[float]:
        return [self.measure(record) for record in records]
