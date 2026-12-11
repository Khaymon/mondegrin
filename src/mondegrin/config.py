from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .aspects import ASPECTS, Aspect


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    aspects: list[dict[str, Any]] = Field(min_length=1)


def load_aspects(path: Path) -> list[Aspect]:
    location = str(path)
    try:
        config = AnalysisConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        selected = []
        seen = set()
        for index, entry in enumerate(config.aspects):
            location = f"{path}: aspects[{index}]"
            name = entry.get("name")
            if not isinstance(name, str) or name not in ASPECTS:
                raise ValueError(f"{location}.name: неизвестный аспект {name!r}")
            if name in seen:
                raise ValueError(f"{location}.name: аспект {name!r} указан дважды")
            seen.add(name)
            params = {k: v for k, v in entry.items() if k != "name"}
            selected.append(ASPECTS[name].model_validate(params))
        return selected
    except (ValidationError, yaml.YAMLError) as exc:
        raise ValueError(f"{location}: {exc}") from exc
