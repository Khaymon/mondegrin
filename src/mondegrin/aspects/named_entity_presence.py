"""Group recordings using prepared name annotations."""

from typing import Literal

from mondegrin.aspects.base import Aspect, Partition
from mondegrin.models.registry import Requirement
from mondegrin.records import Record, TagMention


class NamedEntityPresence(Aspect):
    type: Literal["named_entity_presence"] = "named_entity_presence"
    title = "Named-entity presence"

    requirements = [Requirement.NER_TAGGER]

    @staticmethod
    def mentions(record: Record) -> list[TagMention]:
        tags = record.annotations.text.tag_mentions
        if tags is None:
            raise ValueError(f"Missing NER annotations for line {record.line}")
        return [tag for tag in tags if tag.label in {"PERSON", "ORG"}]

    def group(self, records: list[Record]) -> Partition:
        groups: dict[str, list[Record]] = {"Detected name": [], "No detected name": []}
        for record in records:
            found = self.mentions(record)
            groups["Detected name" if found else "No detected name"].append(record)
        return Partition(
            rule="English person and organization names detected in the reference by spaCy.",
            groups=groups,
        )
