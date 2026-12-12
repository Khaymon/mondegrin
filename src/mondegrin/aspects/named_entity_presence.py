"""Group recordings using prepared name annotations."""

from typing import Literal

from mondegrin.aspects.base import Aspect, Partition
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class NamedEntityPresence(Aspect):
    type: Literal["named_entity_presence"] = "named_entity_presence"
    title = "Named-entity presence"

    requirements = [Requirement.ENGLISH_NAMES]

    def group(self, records: list[Record]) -> Partition:
        groups: dict[str, list[Record]] = {"Detected name": [], "No detected name": []}
        mentions = {}
        for record in records:
            found = record.text_annotations.name_mentions
            if found is None:
                raise ValueError(f"Missing name annotations for line {record.line}")
            mentions[record.line] = found
            groups["Detected name" if found else "No detected name"].append(record)
        return Partition(
            rule="English person and organization names detected in the reference by spaCy.",
            groups=groups,
            name_mentions=mentions,
        )
