"""Dataset loading and corpus-level WER statistics."""

import json
import sys
import wave
from collections import Counter
from collections.abc import Collection
from contextlib import nullcontext
from pathlib import Path

from tqdm import tqdm

from mondegrin.alignment import align, words
from mondegrin.inference import InferenceError, InferencePool
from mondegrin.models.registry import Requirement, build_adapters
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


def load(path: Path, *, requirements: Collection[Requirement] = ()):
    """Prepare records, caching requested audio annotations by path."""
    adapters = build_adapters(requirements)
    pending_rows = []
    excluded = 0
    with (
        path.open(encoding="utf-8-sig") as source,
        InferencePool(adapters) if adapters else nullcontext() as pool,
    ):
        total = None
        if sys.stderr.isatty() and source.seekable():
            total = sum(1 for _ in source)
            source.seek(0)
        rows = tqdm(
            source, total=total, desc="Analyzing dataset", unit="line", disable=None
        )
        for line, raw in enumerate(rows, 1):
            try:
                if pool:
                    pool.check_failure()
                if not raw.strip():
                    continue
                audio, reference, prediction = _parse_row(raw, path.parent)
                ref = words(reference)
                if not ref:
                    excluded += 1
                    continue
                distance, _ = align(ref, words(prediction))
                if pool:
                    pool.submit(audio, line)
                pending_rows.append(
                    dict(
                        line=line,
                        audio=audio,
                        reference=reference,
                        prediction=prediction,
                        length=len(ref),
                        errors=distance,
                    )
                )
            except InferenceError as exc:
                raise ValueError(f"{path}, line {exc.line}: {exc}") from exc
            except (ValueError, wave.Error, EOFError, OSError) as exc:
                if pool:
                    try:
                        pool.finish(before_line=line)
                    except InferenceError as earlier:
                        raise ValueError(
                            f"{path}, line {earlier.line}: {earlier}"
                        ) from earlier
                raise ValueError(f"{path}, line {line}: {exc}") from exc
        try:
            annotations = pool.finish() if pool else {}
        except InferenceError as exc:
            raise ValueError(f"{path}, line {exc.line}: {exc}") from exc
    records = []
    for row in pending_rows:
        try:
            records.append(Record(**row, **annotations.get(row["audio"], {})))
        except ValueError as exc:
            raise ValueError(f"{path}, line {row['line']}: {exc}") from exc
    return records, excluded


def totals(group):
    return sum(r.errors for r in group), sum(r.length for r in group)


def bootstrap_rates(group, rng, repetitions):
    # Sampling multinomial counts of identical (errors, words) pairs is
    # equivalent to resampling complete records with replacement.
    counts = Counter((r.errors, r.length) for r in group)
    bins = []
    remaining = len(group)
    for (errors, length), count in counts.items():
        bins.append((errors, length, count / remaining))
        remaining -= count
    for _ in range(repetitions):
        draws = len(group)
        errors = length = 0
        for e, n, probability in bins:
            if not draws:
                break
            k = draws if probability == 1 else rng.binomialvariate(draws, probability)
            errors += k * e
            length += k * n
            draws -= k
        yield errors / length
