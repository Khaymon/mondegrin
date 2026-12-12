from pathlib import Path
from typing import Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from mondegrin.aspects import ConfiguredAspect


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_group_size: int = Field(default=10, ge=2, strict=True)
    aspects: list[ConfiguredAspect] = Field(min_length=1)

    @field_validator("aspects")
    @classmethod
    def unique_aspects(cls, aspects: list[ConfiguredAspect]) -> list[ConfiguredAspect]:
        if len({aspect.type for aspect in aspects}) != len(aspects):
            raise ValueError("each aspect may be listed only once")
        return aspects

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        try:
            with path.open(encoding="utf-8-sig") as source:
                return cls.model_validate(yaml.safe_load(source))
        except (ValidationError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
