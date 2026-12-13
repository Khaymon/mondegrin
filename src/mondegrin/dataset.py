"""Prepare scored records from a dataset."""

import json
import sys
import wave
from collections.abc import Collection
from contextlib import nullcontext
from pathlib import Path

from tqdm import tqdm

from mondegrin.alignment import align, words
from mondegrin.models.pool import InferenceError, InferencePool, PoolSettings
from mondegrin.models.registry import Requirement, build_models
from mondegrin.records import Record


def _parse_row(raw: str, directory: Path) -> tuple[Path, str, str]:
    obj = json.loads(raw)
    if (
        not isinstance(obj, dict)
        or set(obj) != {"audio", "reference", "prediction"}
        or not all(isinstance(v, str) for v in obj.values())
    ):
        raise ValueError(
            "expected exactly three string fields: audio, reference, prediction"
        )
    audio = directory / obj["audio"]
    if audio.suffix.lower() not in {".wav", ".mp3"} or not audio.is_file():
        raise ValueError(f"expected an existing WAV or MP3 file: {audio}")
    if audio.suffix.lower() == ".wav":
        with wave.open(str(audio)) as stream:
            if stream.getcomptype() != "NONE":
                raise ValueError("expected a PCM WAV file")
    return audio, obj["reference"], obj["prediction"]


def prepare_records(
    path: Path, *, requirements: Collection[Requirement] = ()
) -> tuple[list[Record], int]:
    """Prepare scored records with requested model annotations and return the excluded row count."""
    models = build_models(requirements)
    records: list[Record] = []
    seen_paths: set[Path] = set()
    excluded = 0
    with (
        path.open(encoding="utf-8-sig") as source,
        InferencePool(models, PoolSettings.for_dataset(path))
        if models
        else nullcontext() as pool,
    ):
        total = None
        if sys.stderr.isatty() and source.seekable():
            total = sum(1 for _ in source)
            source.seek(0)
        rows = tqdm(
            source, total=total, desc="Analyzing dataset", unit="line", disable=None
        )
        try:
            for line, raw in enumerate(rows, 1):
                if pool:
                    pool.check_failure()
                if not raw.strip():
                    continue
                try:
                    audio, reference, prediction = _parse_row(raw, path.parent)
                    ref = words(reference)
                    if not ref:
                        excluded += 1
                        continue
                    if audio in seen_paths:
                        raise ValueError(f"Duplicate audio path: {audio}")
                    seen_paths.add(audio)
                    distance, _ = align(ref, words(prediction))
                    record = Record(
                        line=line,
                        audio=audio,
                        reference=reference,
                        prediction=prediction,
                        length=len(ref),
                        errors=distance,
                    )
                except (ValueError, wave.Error, EOFError, OSError) as exc:
                    if pool:
                        pool.finish()
                    raise ValueError(f"{path}, line {line}: {exc}") from exc
                if pool:
                    pool.submit(audio, line, reference, prediction)
                records.append(record)
            annotations = pool.finish() if pool else {}
        except InferenceError as exc:
            raise ValueError(f"{path}, line {exc.line}: {exc}") from exc
    if annotations:
        for record in records:
            record.annotations = annotations[record.audio]
    return records, excluded
