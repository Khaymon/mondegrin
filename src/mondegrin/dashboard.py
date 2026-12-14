"""Export each recording once, with ordered membership for the browser."""

import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf
from tqdm import tqdm

from mondegrin.alignment import align, words
from mondegrin.aspects import Aspect, Partition
from mondegrin.records import Record


def _waveform(path: Path) -> dict | None:
    """Summarize the signal for offline display without embedding the audio."""
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, OSError):
        # Text-only reports can reference audio that is unavailable at export.
        return None
    if not len(samples):
        return None
    starts = np.arange(88) * len(samples) // 88
    peaks = np.maximum.reduceat(np.abs(samples), starts, axis=0).max(axis=1)
    maximum = peaks.max()
    if maximum > 0:
        peaks = np.sqrt(peaks / maximum)
    return {
        "duration": len(samples) / rate,
        "peaks": np.rint(16 * peaks).astype(int).tolist(),
    }


def _clip(record: Record, directory: Path) -> dict:
    _, edits = align(words(record.reference), words(record.prediction), traceback=True)
    relative = Path(os.path.relpath(record.audio, directory))
    return {
        "url": quote(relative.as_posix()),
        "waveform": _waveform(record.audio),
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
        aspects.append(
            {
                "groupLabel": aspect.group_label,
                "title": aspect.title,
                "ends": aspect.ends,
                "buckets": buckets,
            }
        )

    rows = [
        {
            "line": r.line,
            "words": r.length,
            "errors": r.errors,
            "ids": ids[r.line],
            "clip": _clip(r, output.parent) if r.errors else None,
        }
        for r in tqdm(records, desc="Building dashboard", unit="record", disable=None)
    ]
    return {"name": name, "excluded": excluded, "aspects": aspects, "rows": rows}
