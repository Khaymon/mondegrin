from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from yaml.constructor import ConstructorError

from mondegrin.aspects import ASPECTS, Aspect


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
    aspects: list[Aspect] = Field(min_length=1)

    @field_validator("aspects", mode="before")
    @classmethod
    def resolve_aspects(cls, entries: object) -> list[Aspect]:
        if not isinstance(entries, list):
            raise ValueError("expected a list of aspects")
        selected = []
        seen = set()
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"aspects[{index}]: expected a mapping")
            name = entry.get("name")
            if not isinstance(name, str) or name not in ASPECTS:
                raise ValueError(f"aspects[{index}].name: unknown aspect {name!r}")
            if name in seen:
                raise ValueError(
                    f"aspects[{index}].name: aspect {name!r} is listed twice"
                )
            seen.add(name)
            params = {k: v for k, v in entry.items() if k != "name"}
            try:
                selected.append(ASPECTS[name].model_validate(params))
            except ValidationError as exc:
                raise ValueError(f"aspects[{index}]: {exc}") from exc
        return selected


def load_config(path: Path) -> AnalysisConfig:
    try:
        with path.open(encoding="utf-8-sig") as source:
            return AnalysisConfig.model_validate(yaml.load(source, Loader=ConfigLoader))
    except (ValidationError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
