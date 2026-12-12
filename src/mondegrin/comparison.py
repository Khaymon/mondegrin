"""Corpus WER and recording-level bootstrap tests on a fixed partition."""

from collections import Counter
from collections.abc import Collection, Iterator
from random import Random

from pydantic import BaseModel

from mondegrin.aspects import Partition
from mondegrin.aspects.base import NameMention
from mondegrin.records import Record


class GroupStats(BaseModel):
    records: list[Record]
    errors: int
    words: int

    @property
    def wer(self) -> float | None:
        return self.errors / self.words if self.words else None


class Comparison(BaseModel):
    label: str
    other_size: int
    other_wer: float | None
    difference: float | None
    interval: tuple[float, float] | None


class AspectResult(BaseModel):
    name_mentions: dict[int, list[NameMention]] | None = None

    rule: str
    groups: dict[str, GroupStats]
    tests: list[Comparison]
    problems: list[str]
    confidence: float | None
    repetitions: int


def totals(group: Collection[Record]) -> tuple[int, int]:
    return sum(r.errors for r in group), sum(r.length for r in group)


def bootstrap_rates(
    group: Collection[Record], rng: Random, repetitions: int
) -> Iterator[float]:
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


def bootstrap_interval(records, others, repetitions):
    rng = Random(42)
    differences = sorted(
        a - b
        for a, b in zip(
            bootstrap_rates(records, rng, repetitions),
            bootstrap_rates(others, rng, repetitions),
            strict=True,
        )
    )
    # With m tests we draw 5000*m times. Bonferroni's .025/m tail
    # therefore always spans 125 draws, preserving the binary endpoints.
    return differences[124], differences[-125]


def compare_partition(partition: Partition, minimum: int) -> AspectResult:
    groups = {}
    for label, records in partition.groups.items():
        errors, words = totals(records)
        groups[label] = GroupStats(records=records, errors=errors, words=words)

    size = sum(len(g.records) for g in groups.values())
    all_errors = sum(g.errors for g in groups.values())
    all_words = sum(g.words for g in groups.values())
    nonempty = [label for label, g in groups.items() if g.records]
    binary = len(nonempty) == 2
    labels = nonempty[:1] if binary else nonempty
    eligible = {
        label
        for label in labels
        if minimum <= len(groups[label].records) <= size - minimum
    }
    repetitions = 5000 * len(eligible)
    problems = []
    tests = []
    for label in labels:
        group = groups[label]
        other_words = all_words - group.words
        other_wer = (all_errors - group.errors) / other_words if other_words else None
        difference = group.wer - other_wer if other_wer is not None else None
        interval = None
        if label in eligible:
            others = [r for key, g in groups.items() if key != label for r in g.records]
            interval = bootstrap_interval(group.records, others, repetitions)
            if interval[0] > 0:
                problems.append(label)
            elif binary and interval[1] < 0:
                problems.append(nonempty[1])
        tests.append(
            Comparison(
                label=label,
                other_size=size - len(group.records),
                other_wer=other_wer,
                difference=difference,
                interval=interval,
            )
        )
    return AspectResult(
        name_mentions=partition.name_mentions,
        rule=partition.rule,
        groups=groups,
        tests=tests,
        problems=problems,
        confidence=1 - 0.05 / len(eligible) if eligible else None,
        repetitions=repetitions,
    )
