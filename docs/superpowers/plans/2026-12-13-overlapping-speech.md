# Overlapping Speech Ratio Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task by task. Steps use checkbox syntax for tracking.

**Goal:** Compare ASR errors by the fraction of each utterance containing simultaneous speech.

**Architecture:** Run a local segmentation model when the aspect is selected. Store one ratio in AudioAnnotations and group it with QuantileAspect.

**Tech Stack:** Python, NumPy, ONNX Runtime CPU, Pydantic and unittest.

**Spec:** [Overlapping speech design](../specs/2026-12-13-overlapping-speech-design.md)

## Global constraints

Use total recording duration including silence. Count each instant once. Default to the corpus 80th percentile and preserve existing tie behavior.

## Review focus

- Count all three possible speaker pairs equivalently.
- Ignore padding in short clips and partial final windows.
- Preserve overlap duration across inference window boundaries.
- Distinguish a missing annotation from a measured zero.
- Keep ties at zero together, including all-zero corpora.

### Task 1. Measure overlap from the waveform

**Files:** Create src/mondegrin/models/overlap.py and tests/test_overlap.py. Extend AudioAnnotations in src/mondegrin/records.py.

**Interface:** OverlapDetector(AudioModel) consumes MONO_16K and returns a single overlapping_speech_ratio float from annotate(samples). Declare Resource.CPU. Add an optional finite annotation constrained to [0, 1].

- [ ] Write unit tests with deterministic frame logits. Check single-speaker and silence frames yield zero, every pair class yields one, and mixed frames contribute only their elapsed samples. Test overlap crossing 10 seconds, a final partial frame and a clip shorter than one model frame. Assert fully overlapping predictions yield exactly 1 even with padding.
- [ ] Run uv run python -m unittest discover -s tests -p test_overlap.py and confirm failure on the missing detector.
- [ ] Load the local full-precision ONNX export from MONDEGRIN_OVERLAP_MODEL_PATH once per detector. Validate input and output contracts, including seven output classes. Run contiguous ten-second windows, zero-padding only the final window. Verify preprocessing against the export's processor config. Decode frame argmax classes 4–6 as overlap. Assign samples to the nearest frame center using the model's receptive-field offset and stride, extending edge frames to window boundaries and clipping to actual audio length. Sum covered samples and divide once by input length. The checkpoint represents simultaneous speech with pair classes and cannot distinguish a third concurrent voice. [Model classes](https://huggingface.co/pyannote/segmentation-3.0) · [ONNX export](https://huggingface.co/onnx-community/pyannote-segmentation-3.0)
- [ ] Run the unit tests and a local-weight smoke test on short and multi-window audio. Compare frame classes on one ten-second fixture with the export's reference processor and confirm the detector's frame-to-time mapping before accepting the adapter.
- [ ] Commit the detector, annotation and tests together.

### Task 2. Configure and report the aspect

**Files:** Create src/mondegrin/aspects/overlapping_speech_ratio.py and tests/aspects/test_overlapping_speech_ratio.py. Update src/mondegrin/models/registry.py, src/mondegrin/aspects/__init__.py, tests/test_report.py and README.md.

**Interface:** OverlappingSpeechRatio(QuantileAspect) requires Requirement.OVERLAP and reads record.annotations.audio.overlapping_speech_ratio in measure(record).

- [ ] Test configured aspect parsing, custom quantiles and missing annotations with file and line context. For scores [0, 0, 0, 0, 0.4] assert group sizes [4, 1]. For five zeros assert [5, 0]. Exercise report generation with the registered detector replaced by a deterministic fake and verify the reported cutoff. Check configurations omitting the aspect do not construct its detector.
- [ ] Run uv run python -m unittest discover -s tests and confirm the new cases fail.
- [ ] Register the factory and discriminated aspect type. Default quantiles to [0.8], describe the full-duration denominator, and delegate grouping to QuantileAspect. Document the YAML entry, the local ONNX file and the environment setting.
- [ ] Repeat the full test command and verify the report fixture renders both quantile groups with sufficient records for the configured minimum group size.
- [ ] Commit the aspect, integration, documentation and tests together.
