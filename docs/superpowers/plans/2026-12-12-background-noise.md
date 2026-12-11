# Background noise implementation plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans. Track steps using the checkboxes.

**Goal:** Compare corpus WER across utterance-level DNSMOS BAK slices and rank significant findings by total edits.

**Architecture:** Prepare BAK once per distinct recording during loading. Reuse QuantileAspect and existing statistical comparisons. Render corpus totals once independently of the number of aspects.

**Tech stack:** Python 3.13, ONNX Runtime CPU, SoundFile, SciPy, Pydantic, Jinja2.

**Spec:** [Approved design](../specs/2026-12-12-background-noise-design.md)

## Global constraints

Local inference, PCM WAV and MP3, configurable quantiles with default [0.2], existing minimum group size and significance tests.

## Review focus

- Short audio repeats to the model window length.
- Repeated audio paths share inference while retaining separate transcripts.
- Ties at the cutoff stay together.
- Empty corpora have no defined WER.
- Multiple aspects never multiply corpus totals.

## 1. Score whole utterances

- [ ] Add tests/test_background_noise.py covering short mono, stereo resampling, zero duration and averaging calibrated BAK across multiple windows. Check the numerical result against the official Microsoft scorer on a fixed short clip.
- [ ] Run the new tests and confirm missing scorer failure.
- [ ] Add src/mondegrin/dnsmos.py with DNSMOS.score(audio: Path) -> float. Use pinned standard P.835 weights, validated checksum and verified redistribution terms, ONNX Runtime CPU, 16 kHz mono, 9.01 s windows, official repetition, stride and BAK polynomial. Bundle verified weights for offline use. Declare runtime dependency in pyproject.toml and update uv.lock.
- [ ] Run scorer tests and verify the installed wheel contains loadable weights. Commit scorer and tests.

## 2. Integrate the aspect

- [ ] Extend tests/test_background_noise.py with registration, YAML override, repeated path, disabled scoring, ties and all-equal scores. Confirm failures.
- [ ] Add optional background_noise_bak to records.py and Requirement.DNSMOS to analysis.py. Lazily load and cache scorer only for requested nonempty references. Implement BackgroundNoise in aspects/background_noise.py using QuantileAspect with inherited validation and default [0.2]. Register in aspects/__init__.py.
- [ ] Run the aspect tests and verify the rule includes the observed BAK cutoff. Commit the integration.

## 3. Present findings and examples

- [ ] Extend tests/test_report.py with a smaller group containing more errors, overlapping aspects, an empty corpus and a nonsignificant group. Verify expected order, corpus totals, omission of nonsignificant findings and example BAK. Confirm failures.
- [ ] Update report.py and templates/report.html to compute corpus totals from one complete partition, show total edits over reference words and rank findings by edit counts. Display group count, errors out of corpus errors, group and complement WER, and link to examples. Preserve existing confidence interval logic. Render BAK in templates/examples.html when available.
- [ ] Document configuration and tie behavior in README.md. Run the entire test suite and generate an offline report through the CLI with multiple aspects. Inspect the cutoff, summary order, example link, audio and BAK. Commit report changes.
