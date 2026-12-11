# Words per Second Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare corpus WER across groups defined by reference words per second of recorded audio.

**Architecture:** Generalize the existing quantile aspect so each subclass supplies a measurement and description. Share the existing duration reader between audio length and the new rate aspect.

**Tech Stack:** Python 3.13, Pydantic 2, SoundFile, PyYAML, unittest, uv.

**Spec:** [Words per second design](../specs/2026-12-11-words-per-second-design.md)

## Global Constraints

- Use the normalized reference count and the entire recording duration, including pauses.
- Keep existing YAML names, nearest-rank thresholds, ties, default CLI behavior, statistical comparisons and audio examples.
- Register `words_per_second` and add it to the example config with `quantiles: [0.2, 0.8]`. Use English in code and reports.

## Review Focus

1. Equal durations with different reference lengths must yield different rates.
2. Changing only the prediction must preserve the rate.
3. Equal rates on a quantile boundary must stay together, even across different recording lengths.
4. Zero-duration inputs must produce a diagnostic containing both path and dataset line.
5. The sample config must render all three aspects through the normal CLI.

### Task 1: Generalize quantile grouping and share the duration reader

**Files:** Rename `src/mondegrin/aspects/quantile_length.py` to `quantile.py`; update `reference_length.py` and `audio_length.py`. Use existing tests in `tests/test_aspects.py`, `tests/test_audio_length.py` and `tests/test_report.py`.

**Interfaces:** `QuantileAspect.measure(record: Record) -> float`, with class attributes for the measurement symbol (default L) and its description. `audio_length.duration_seconds(record: Record) -> float` wraps the existing SoundFile call and preserves its read-error diagnostic.

- [ ] Run `uv run --locked python -m unittest discover -s tests -q` for the working-tree baseline. Use the existing aspects package in this checkout, including its uncommitted changes.
- [ ] Exercise the generalized grouping with a test-only rate measurement and its own symbol. Assert the labels use that symbol and ties remain in the lower bin. Run the test before implementing the interface.
- [ ] Rename the class, fields and internal variables to describe a measurement. Adapt the two existing subclasses and extract the duration helper. Keep both length aspects' labels and numerical results.
- [ ] Run the full suite and commit the refactor with its tests, excluding generated reports and sample audio.

### Task 2: Add the rate aspect and run it through the report

**Files:** Create `src/mondegrin/aspects/words_per_second.py` and `tests/test_words_per_second.py`. Update `src/mondegrin/aspects/__init__.py`, `config.yaml` and the aspect documentation in `README.md`.

**Interface:** `WordsPerSecond(QuantileAspect).measure(record: Record) -> float`. YAML selects the class with `name: words_per_second`.

- [ ] Write failing measurement tests using silent PCM WAV fixtures of known duration. A ten-second recording with ten reference words should give 1 word/s, five words should give 0.5, and an empty prediction should not change either value. Include a tie between 10 words / 10 seconds and 2 words / 2 seconds. A valid zero-frame WAV must raise an error containing the path and line.
- [ ] Register the aspect, divide `Record.length` by `duration_seconds(record)` and reject zero duration before division. Describe the measurement in the report as reference words per second including pauses. Add the configured quantiles to the sample YAML and README.
- [ ] Run the full suite, then `uv run --locked mondegrin analyze data/dataset.jsonl --config config.yaml -o /tmp/mondegrin-words-per-second.html`. Confirm that all three aspect sections appear, the rate section has three groups and their sizes sum to the 73 accepted recordings.
- [ ] Commit the feature and verification tests.
