"""Grouping rules for comparisons of whole recordings."""

import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from .analysis import Record


class Partition(BaseModel):
    rule: str
    groups: dict[str, list[Record]] = Field(min_length=1)

    def check_membership(self, records: list[Record]) -> None:
        assigned = Counter(r.line for group in self.groups.values() for r in group)
        if assigned != Counter(r.line for r in records):
            raise ValueError("Разбиение должно включать каждую входную запись ровно один раз.")


class Aspect(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: ClassVar[str]

    @abstractmethod
    def group(self, records: list[Record]) -> Partition:
        """Assign every input record to exactly one named group."""


class ReferenceLength(Aspect):
    title = "Длина эталона"
    quantile: float = Field(default=0.25, gt=0, lt=1)

    def group(self, records: list[Record]) -> Partition:
        lengths = sorted(r.length for r in records)
        groups = {"Короткие": [], "Более длинные": []}
        rule = f"Квантиль длины эталона — {self.quantile:g}."
        if lengths:
            cutoff = lengths[math.ceil(self.quantile * len(lengths)) - 1]
            rule += f" Короткие реплики — до {cutoff} слов включительно."
            for record in records:
                label = "Короткие" if record.length <= cutoff else "Более длинные"
                groups[label].append(record)
        return Partition(rule=rule, groups=groups)


ASPECTS: dict[str, type[Aspect]] = {"reference_length": ReferenceLength}
