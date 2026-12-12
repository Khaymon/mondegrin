"""Word alignment and corpus-level WER comparisons."""

import json
import sys
import unicodedata
import wave
from collections import Counter
from collections.abc import Collection
from enum import StrEnum
from functools import cache
from pathlib import Path

from tqdm import tqdm

from mondegrin.records import Record


def words(text):
    return "".join(
        " " if unicodedata.category(c).startswith("P") else c for c in text.casefold()
    ).split()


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
                directions.append(
                    0 if best == diagonal else 1 if best == deletion else 2
                )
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


class Requirement(StrEnum):
    DNSMOS = "dnsmos"
    VAD = "vad"


def load(path: Path, *, requirements: Collection[Requirement] = ()):
    """Prepare records for grouping, sharing VAD annotations for repeated audio paths."""
    detect_speech = None
    if Requirement.VAD in requirements:
        from mondegrin.models.vad import SileroVAD

        detect_speech = cache(SileroVAD().detect)
    score_noise = None
    records = []
    excluded = 0
    with path.open(encoding="utf-8-sig") as source:
        total = None
        if sys.stderr.isatty() and source.seekable():
            total = sum(1 for _ in source)
            source.seek(0)
        rows = tqdm(
            source, total=total, desc="Analyzing dataset", unit="line", disable=None
        )
        for line, raw in enumerate(rows, 1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
                if (
                    not isinstance(obj, dict)
                    or set(obj) != {"audio", "reference", "prediction"}
                    or not all(isinstance(v, str) for v in obj.values())
                ):
                    raise ValueError(
                        "expected exactly three string fields: audio, reference, prediction"
                    )
                audio = path.parent / obj["audio"]
                if audio.suffix.lower() not in {".wav", ".mp3"} or not audio.is_file():
                    raise ValueError(f"expected an existing WAV or MP3 file: {audio}")
                if audio.suffix.lower() == ".wav":
                    with wave.open(str(audio)) as stream:
                        if stream.getcomptype() != "NONE":
                            raise ValueError("expected a PCM WAV file")
                ref = words(obj["reference"])
                if not ref:
                    excluded += 1
                    continue
                distance, _ = align(ref, words(obj["prediction"]))
                if Requirement.DNSMOS in requirements and score_noise is None:
                    from mondegrin.models.dnsmos import DNSMOS

                    score_noise = cache(DNSMOS().score)
                records.append(
                    Record(
                        line=line,
                        audio=audio,
                        reference=obj["reference"],
                        prediction=obj["prediction"],
                        length=len(ref),
                        errors=distance,
                        background_noise_bak=score_noise(audio)
                        if score_noise
                        else None,
                        speech_activity=detect_speech(audio) if detect_speech else None,
                    )
                )
            except (ValueError, wave.Error, EOFError, OSError) as exc:
                raise ValueError(f"{path}, line {line}: {exc}") from exc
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
