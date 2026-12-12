import math
from abc import abstractmethod
from bisect import bisect_left
from decimal import Decimal
from itertools import pairwise
from typing import Annotated, ClassVar

from pydantic import Field, field_validator

from mondegrin.analysis import Record
from mondegrin.aspects.base import Aspect, Partition

Quantiles = list[Annotated[float, Field(gt=0, lt=1)]]


class CorpusQuantileAspect(Aspect):
    description: ClassVar[str]
    quantiles: Quantiles = Field(default_factory=lambda: [0.25], min_length=1)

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
        boundaries = [f"Q({q})" for q in (0, *self.quantiles, 1)]
        labels = [f"[{boundaries[0]}, {boundaries[1]}]"]
        labels.extend(f"({low}, {high}]" for low, high in pairwise(boundaries[1:]))
        groups = {label: [] for label in labels}
        if not records:
            return Partition(
                rule="No recordings available to calculate quantiles.", groups=groups
            )

        values = self.measures(records)
        ordered = sorted(values)
        ranks = [math.ceil(Decimal(str(q)) * len(values)) for q in self.quantiles]
        cutoffs = [ordered[rank - 1] for rank in ranks]
        for record, value in zip(records, values, strict=True):
            group_index = bisect_left(cutoffs, value)
            groups[labels[group_index]].append(record)

        thresholds = ", ".join(
            f"{name} = {cutoff}"
            for name, cutoff in zip(
                boundaries, [ordered[0], *cutoffs, ordered[-1]], strict=True
            )
        )
        return Partition(rule=f"{self.description} {thresholds}.", groups=groups)


class QuantileAspect(CorpusQuantileAspect):
    @abstractmethod
    def measure(self, record: Record) -> float:
        """Measure one recording in the units given by the aspect description."""

    def measures(self, records: list[Record]) -> list[float]:
        return [self.measure(record) for record in records]
