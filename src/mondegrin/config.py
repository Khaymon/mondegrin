from pathlib import Path

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)
from yaml.constructor import ConstructorError

from mondegrin.aspects import ConfiguredAspect


class ConfigLoader(yaml.SafeLoader):
    def construct_object(self, node, deep=False):
        try:
            return super().construct_object(node, deep)
        except (ValueError, OverflowError) as exc:
            raise ConstructorError(None, None, str(exc), node.start_mark) from exc

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep)
            try:
                duplicate = key in result
            except TypeError as exc:
                raise ConstructorError(
                    None, None, "invalid mapping key", key_node.start_mark
                ) from exc
            if duplicate:
                raise ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            result[key] = self.construct_object(value_node, deep)
        return result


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


def load_config(path: Path) -> AnalysisConfig:
    try:
        with path.open(encoding="utf-8-sig") as source:
            return AnalysisConfig.model_validate(yaml.load(source, Loader=ConfigLoader))
    except (ValidationError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
