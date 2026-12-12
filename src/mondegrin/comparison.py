"""Corpus WER and recording-level bootstrap tests on a fixed partition."""

import random

from pydantic import BaseModel

from mondegrin.analysis import Record, bootstrap_rates, totals
from mondegrin.aspects import Partition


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
    rule: str
    groups: dict[str, GroupStats]
    tests: list[Comparison]
    problems: list[str]
    confidence: float | None
    repetitions: int


def bootstrap_interval(records, others, repetitions):
    rng = random.Random(42)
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
        rule=partition.rule,
        groups=groups,
        tests=tests,
        problems=problems,
        confidence=1 - 0.05 / len(eligible) if eligible else None,
        repetitions=repetitions,
    )
