"""Word alignment and corpus-level WER comparisons."""

import json
import math
import random
import unicodedata
import wave
from collections import Counter
from pathlib import Path

from pydantic import BaseModel


def words(text):
    return "".join(" " if unicodedata.category(c).startswith("P") else c
                   for c in text.casefold()).split()


def align(reference, prediction, *, traceback=False):
    """Levenshtein distance; retain backpointers only for displayed examples."""
    previous = list(range(len(prediction) + 1))
    steps = []
    for i, ref in enumerate(reference, 1):
        row = [i]
        directions = bytearray()
        for j, hyp in enumerate(prediction, 1):
            diagonal = previous[j - 1] + (ref != hyp)
            deletion = previous[j] + 1
            insertion = row[-1] + 1
            best = min(diagonal, deletion, insertion)
            row.append(best)
            if traceback:
                directions.append(0 if best == diagonal else 1 if best == deletion else 2)
        previous = row
        if traceback:
            steps.append(directions)
    edits = []
    if traceback:
        i, j = len(reference), len(prediction)
        while i or j:
            direction = 2 if not i else 1 if not j else steps[i - 1][j - 1]
            ref = reference[i - 1] if direction != 2 else None
            hyp = prediction[j - 1] if direction != 1 else None
            edits.append((ref, hyp))
            i -= direction != 2
            j -= direction != 1
        edits.reverse()
    return previous[-1], edits


class Record(BaseModel):
    line: int
    audio: Path
    reference: str
    prediction: str
    length: int
    errors: int


def load(path):
    records = []
    excluded = 0
    with path.open(encoding="utf-8-sig") as source:
        for line, raw in enumerate(source, 1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
                if (not isinstance(obj, dict) or set(obj) != {"audio", "reference", "prediction"}
                        or not all(isinstance(v, str) for v in obj.values())):
                    raise ValueError("ожидаются три строки audio, reference, prediction")
                audio = path.parent / obj["audio"]
                if audio.suffix.lower() not in {".wav", ".mp3"} or not audio.is_file():
                    raise ValueError(f"не найден файл WAV или MP3: {audio}")
                if audio.suffix.lower() == ".wav":
                    with wave.open(str(audio)) as stream:
                        if stream.getcomptype() != "NONE":
                            raise ValueError("ожидается WAV PCM")
                ref = words(obj["reference"])
                if not ref:
                    excluded += 1
                    continue
                distance, _ = align(ref, words(obj["prediction"]))
                records.append(Record(
                    line=line,
                    audio=audio,
                    reference=obj["reference"],
                    prediction=obj["prediction"],
                    length=len(ref),
                    errors=distance,
                ))
            except (ValueError, wave.Error, EOFError, OSError) as exc:
                raise ValueError(f"{path}, строка {line}: {exc}") from exc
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


def compare(records, q, minimum):
    lengths = sorted(r.length for r in records)
    cutoff = lengths[math.ceil(q * len(lengths)) - 1] if lengths else None
    short = [r for r in records if r.length <= cutoff]
    long = [r for r in records if r.length > cutoff]
    interval = None
    if min(len(short), len(long)) >= minimum:
        rng = random.Random(42)
        differences = sorted(a - b for a, b in zip(
            bootstrap_rates(short, rng, 5000), bootstrap_rates(long, rng, 5000)))
        interval = differences[124], differences[4875]
    return cutoff, short, long, interval
