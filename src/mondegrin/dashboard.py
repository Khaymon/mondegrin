"""Export each recording once, with ordered membership for the browser."""

import os
from pathlib import Path
from urllib.parse import quote

from mondegrin.alignment import align, words
from mondegrin.aspects import Aspect, Partition
from mondegrin.records import Record


def _clip(record: Record, directory: Path) -> dict:
    _, edits = align(words(record.reference), words(record.prediction), traceback=True)
    relative = Path(os.path.relpath(record.audio, directory))
    return {
        "url": quote(relative.as_posix()),
        "reference": record.reference,
        "prediction": record.prediction,
        "edits": edits,
    }


def build_data(
    name: str,
    records: list[Record],
    partitions: list[tuple[Aspect, Partition]],
    excluded: int,
    output: Path,
) -> dict:
    ids = {record.line: [] for record in records}
    aspects = []
    for aspect, partition in partitions:
        partition.check_membership(records)
        buckets = []
        for index, (label, members) in enumerate(partition.groups.items()):
            for member in members:
                ids[member.line].append(index)
            interval = (
                partition.ranges[index].model_dump() if partition.ranges else None
            )
            buckets.append({"label": label, "range": interval})
        aspects.append({"title": aspect.title, "ends": aspect.ends, "buckets": buckets})

    rows = [
        {
            "line": r.line,
            "words": r.length,
            "errors": r.errors,
            "ids": ids[r.line],
            "clip": _clip(r, output.parent) if r.errors else None,
        }
        for r in records
    ]
    return {"name": name, "excluded": excluded, "aspects": aspects, "rows": rows}
