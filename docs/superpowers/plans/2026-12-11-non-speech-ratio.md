# Non-speech Ratio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare WER across groups defined by the fraction of a recording outside Silero's detected speech intervals.

**Architecture:** Add `NonSpeechRatio(QuantileAspect)` to the existing aspect registry. Its measurement reads the waveform, runs the same local CPU model independently on each clip, and returns a fraction in the range 0–1. The existing quantile partition, statistical comparisons, and report consume that measurement.

**Tech Stack:** Python 3.13, Pydantic 2, SoundFile, Silero VAD, PyTorch CPU, SciPy polyphase resampling, uv, unittest.

**Spec:** [Non-speech ratio design](../specs/2026-12-11-non-speech-ratio-design.md)

## Global Constraints

- Accept the existing WAV/MP3, reference, and prediction inputs. Only the waveform feeds the detector.
- Load the bundled model locally, once per analysis, when the aspect is used. Keep detector dependencies in the optional `vad` extra.
- Use mono 16 kHz audio, threshold 0.5, minimum silence 100 ms, zero speech padding, and zero minimum speech duration.
- Count the union of speech intervals inside the actual resampled audio. Include leading and trailing audio in the denominator.

## Review Focus

1. Overlapping intervals and final-window padding must count each real sample at most once.
2. Empty audio must identify the file and dataset line. A nonempty sub-window clip still has a measurable duration.
3. Stereo MP3 and non-16 kHz WAV must use the same time base as the detector.
4. Preceding clips must not affect a clip's result when the model is reused.
5. The base install must still run existing analyses. Selecting the new aspect without the extra must give an actionable error.

---

### Task 1 — Measure the fraction outside detected speech

**Files:** Create `src/mondegrin/aspects/non_speech_ratio.py` and `tests/test_non_speech_ratio.py`. Update `pyproject.toml` and `uv.lock`.

**Interfaces:** `NonSpeechRatio.measure(self, record: Record) -> float` supplies the metric. In the same module, `non_speech_fraction(total_samples: int, intervals: Iterable[tuple[int, int]]) -> float` takes half-open sample intervals for a nonempty clip.

- [ ] Write the interval tests first. Run `uv run --locked python -m unittest discover -s tests -p test_non_speech_ratio.py` and confirm the missing module fails the tests.

  ```python
  self.assertEqual(non_speech_fraction(10, [(1, 3), (6, 8)]), 0.6)
  self.assertEqual(non_speech_fraction(10, [(9, 20), (-1, 2), (1, 3)]), 0.6)
  self.assertEqual(non_speech_fraction(10, []), 1.0)
  self.assertEqual(non_speech_fraction(10, [(0, 10)]), 0.0)
  ```

- [ ] Add the `vad` extra and lock a Python 3.13-compatible Silero package with bundled weights, CPU Torch, and SciPy. Import these dependencies on demand. Keep a single model on the aspect instance and call Silero's per-recording `get_speech_timestamps` with integer sample coordinates.
- [ ] Implement the measurement. Read float32 frames with SoundFile, average channels, and use `scipy.signal.resample_poly` for rate conversion. Guard zero input frames before resampling. Include the audio path and line in read and empty-input errors.
- [ ] Test silent stereo MP3 and non-16 kHz WAV with the real detector, a clip shorter than one window, and a zero-frame WAV. With the optional extra installed, the focused suite must pass. Using a real sample from `data/`, measure it twice around a different clip and verify identical results. Append several seconds of silence and verify that the ratio increases.
- [ ] Commit the metric, optional dependencies, lockfile, and tests.

### Task 2 — Expose the aspect through YAML and verify the report

**Files:** Update `src/mondegrin/aspects/__init__.py`, `README.md`, and `tests/test_non_speech_ratio.py`.

**Interfaces:** The registry maps `non_speech_ratio` to `NonSpeechRatio`. Its title is `Non-speech ratio` and its description explains the 0–1 scale and audio before and after speech.

- [ ] Test loading `aspects: [{name: non_speech_ratio, quantiles: [0.8]}]` through `load_aspects` before registering it. Then add the registry entry and confirm it returns the new aspect with the requested cutoff.
- [ ] Document the YAML entry and `uv run --extra vad mondegrin analyze data/dataset.jsonl --config analysis.yaml -o report.html` together. In a base installation, exercise both an existing config and a config selecting the new aspect. Verify the latter prints the command to enable the extra.
- [ ] Run `uv run --locked --extra vad python -m unittest discover -s tests -q`. Run the documented command against the local sample using a temporary config and output file. Inspect the new tab for its threshold, both group counts, WER comparison, and playable examples.
- [ ] Commit the registry, documentation, and integration tests.
