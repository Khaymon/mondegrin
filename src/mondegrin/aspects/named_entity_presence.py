"""Group recordings using prepared name annotations."""

from typing import Literal

from pydantic import Field

from mondegrin.aspects.base import Aspect, Partition
from mondegrin.models.registry import Requirement
from mondegrin.records import Record, TagMention


class NamedEntityPresence(Aspect):
    type: Literal["named_entity_presence"] = "named_entity_presence"
    tags: list[str] = Field(default_factory=lambda: ["PERSON", "ORG"], min_length=1)
    title = "Named-entity presence"

    requirements = [Requirement.NER_TAGGER]

    def mentions(self, record: Record) -> list[TagMention]:
        tags = record.annotations.text.tag_mentions
        if tags is None:
            raise ValueError(f"Missing NER annotations for line {record.line}")
        return [tag for tag in tags if tag.label in self.tags]

    def group(self, records: list[Record]) -> Partition:
        labels = ", ".join(self.tags)
        detected = f"Detected {labels}"
        absent = f"No detected {labels}"
        groups: dict[str, list[Record]] = {detected: [], absent: []}
        for record in records:
            found = self.mentions(record)
            groups[detected if found else absent].append(record)
        return Partition(
            rule=f"Reference mentions tagged by spaCy as any of: {labels}.",
            groups=groups,
        )
