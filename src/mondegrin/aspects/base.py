"""Contracts for grouping whole recordings."""

from abc import ABC, abstractmethod
from collections import Counter
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class NameMention(BaseModel):
    text: str
    correct: bool


class Partition(BaseModel):
    name_mentions: dict[int, list[NameMention]] | None = None
    rule: str
    groups: dict[str, list[Record]] = Field(min_length=1)

    def check_membership(self, records: list[Record]) -> None:
        assigned = Counter(r.line for group in self.groups.values() for r in group)
        if assigned != Counter(r.line for r in records):
            raise ValueError("Each input recording must belong to exactly one group.")


class Aspect(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: ClassVar[str]
    requirements: ClassVar[list[Requirement]] = []

    @abstractmethod
    def group(self, records: list[Record]) -> Partition:
        """Assign every input record to exactly one named group."""
