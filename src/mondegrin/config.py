from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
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
    aspects: list[dict[str, Any]] = Field(min_length=1)


def load_aspects(path: Path) -> list[Aspect]:
    location = str(path)
    try:
        with path.open(encoding="utf-8-sig") as source:
            config = AnalysisConfig.model_validate(
                yaml.load(source, Loader=ConfigLoader)
            )
        selected = []
        seen = set()
        for index, entry in enumerate(config.aspects):
            location = f"{path}: aspects[{index}]"
            name = entry.get("name")
            if not isinstance(name, str) or name not in ASPECTS:
                raise ValueError(f"{location}.name: unknown aspect {name!r}")
            if name in seen:
                raise ValueError(f"{location}.name: aspect {name!r} is listed twice")
            seen.add(name)
            params = {k: v for k, v in entry.items() if k != "name"}
            selected.append(ASPECTS[name].model_validate(params))
        return selected
    except (ValidationError, yaml.YAMLError) as exc:
        raise ValueError(f"{location}: {exc}") from exc
