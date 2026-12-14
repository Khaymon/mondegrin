"""Group recordings using prepared name annotations."""

from typing import Literal

from pydantic import Field

from mondegrin.aspects.base import DetectionAspect
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class NamedEntityPresence(DetectionAspect):
    type: Literal["named_entity_presence"] = "named_entity_presence"
    tags: list[str] = Field(min_length=1)
    title: str = "Named-entity presence"

    group_label = "Named entities"
    requirements = [Requirement.NER_TAGGER]

    def detected(self, record: Record) -> bool:
        tags = record.annotations.text.tag_mentions
        if tags is None:
            raise ValueError(f"Missing NER annotations for line {record.line}")
        return any(tag.label in self.tags for tag in tags)
