"""Contracts for grouping whole recordings."""

from abc import ABC, abstractmethod
from collections import Counter
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class BucketRange(BaseModel):
    q0: float
    q1: float
    low: float | None
    high: float | None
    unit: str


class Partition(BaseModel):
    ranges: list[BucketRange] | None = None
    groups: dict[str, list[Record]] = Field(min_length=1)

    @model_validator(mode="after")
    def check_ranges(self) -> Self:
        if self.ranges is not None and len(self.groups) != len(self.ranges):
            raise ValueError("Each quantitative bucket needs a range.")
        return self

    def check_membership(self, records: list[Record]) -> None:
        assigned = Counter(r.line for group in self.groups.values() for r in group)
        if assigned != Counter(r.line for r in records):
            raise ValueError("Each input recording must belong to exactly one group.")


class Aspect(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str
    group_label: ClassVar[str | None] = None
    ends: ClassVar[tuple[str, ...]] = ()
    requirements: ClassVar[list[Requirement]] = []

    @abstractmethod
    def group(self, records: list[Record]) -> Partition:
        """Assign every input record to exactly one named group."""


class DetectionAspect(Aspect):
    @abstractmethod
    def detected(self, record: Record) -> bool:
        """Whether the recording contains the feature."""

    def group(self, records: list[Record]) -> Partition:
        groups: dict[str, list[Record]] = {"Detected": [], "Not detected": []}
        for record in records:
            label = "Detected" if self.detected(record) else "Not detected"
            groups[label].append(record)
        return Partition(groups=groups)
