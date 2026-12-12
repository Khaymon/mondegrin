# Lexical Rarity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare WER across groups of utterances with different mean reference-word IDF.

**Architecture:** Keep one quantile partition algorithm. Give corpus-dependent aspects a batch measurement interface and retain the current per-record interface for existing aspects.

**Tech Stack:** Python 3.13, Pydantic, unittest and the standard library.

**Spec:** [Approved lexical rarity design](../specs/2026-12-12-lexical-rarity-design.md)

## Global Constraints

Use WER normalization and the retained references. Count each word once per reference for document frequency and once per occurrence for the mean. Compute local corpus counts once per grouping. Use natural logarithms and default quantiles `[0.8]`.

## Review Focus

- Repeated tokens contribute at each position to the utterance mean.
- Case and punctuation follow WER normalization.
- Empty normalized references contribute zero documents to the corpus.
- Ties at the cutoff stay in the lower group, including an all-identical corpus.
- Reusing an aspect on another corpus starts with fresh counts.

## Task 1 — Corpus scoring and quantile partition

**Files:** Modify `src/mondegrin/aspects/quantile.py`, create `src/mondegrin/aspects/lexical_rarity.py` and `tests/aspects/test_lexical_rarity.py`.

**Interfaces:** Define `CorpusQuantileAspect.measures(self, records: list[Record]) -> list[float]` in input order. Move the shared quantile configuration and grouping there. Make existing `QuantileAspect` its subclass implementing the batch method through the current abstract `measure`. Implement `LexicalRarity` directly on the corpus base.

- [ ] Write `test_mean_idf_uses_document_frequency_and_token_mean` using “A, a b!” and “a” with unrelated predictions. Assert the first score is approximately `log(2)/3` and the second is zero. In `test_reuse_and_empty_groups`, reuse the instance on two identical references, assert scores `[0, 0]` and group sizes `[2, 0]`, then group an empty list and assert sizes `[0, 0]`.
- [ ] Run `uv run python -m unittest discover -s tests -p test_lexical_rarity.py` and verify the missing aspect causes failure.
- [ ] Implement the interfaces above. Preserve the empty partition path. Tokenize references with `alignment.words`, count document frequencies across sets, and use `math.fsum` for the mean's numerator so reordering tokens preserves ties. Set the title to “Lexical rarity” and explain mean IDF and its direction in the rule.
- [ ] Run `uv run python -m unittest discover -s tests` and verify existing quantile aspects and new measurements pass.
- [ ] Commit the three task files as `Measure lexical rarity across reference utterances`.

## Task 2 — Expose the aspect in YAML and the report

**Files:** Modify `src/mondegrin/aspects/__init__.py`, `tests/test_report.py` and `README.md`.

**Interfaces:** Register and export `LexicalRarity` under YAML name `lexical_rarity`. Use the existing report renderer and examples.

- [ ] Add `test_lexical_rarity_report` with four “a” references, one “a b” and one punctuation-only reference, using the report suite's dataset writer. Select the aspect by name with its default settings. Assert the HTML contains “Lexical rarity”, “IDF”, “Q(0.8) = 0” and the maximum score formatted from `log(5)/2`.
- [ ] Run `uv run python -m unittest discover -s tests -p test_report.py` and verify selection fails for the unregistered aspect.
- [ ] Register the class and document the YAML example, formula, upper group, ties and corpus-relative interpretation in the README.
- [ ] Run `uv run python -m unittest discover -s tests` and `uv run --group lint ruff check src tests`. Expect passing tests and clean lint.
- [ ] Commit the three task files as `Expose lexical rarity in analysis reports`.
