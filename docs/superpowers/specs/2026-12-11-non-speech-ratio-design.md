# Non-speech ratio

## Goal

Let an ASR engineer check whether WER is higher on recordings with a large fraction of time outside detected speech. Use audio from the existing JSONL. The reference and prediction supply WER, while Silero estimates speech from the waveform. The result describes whole recordings. Locating individual recognition errors in time is a separate task.

## Approaches

We considered WebRTC VAD for its small dependency footprint and Silero VAD for its speech detection quality. The user chose Silero after comparing their published results. Package it as an optional `vad` extra and use the bundled CPU model locally. Load it once per analysis when the aspect is selected. If the extra is missing, show the command needed to enable it. [Silero Python package](https://pypi.org/project/silero-vad/)

## Measurement

Decode WAV and MP3 with SoundFile, mix channels to mono, and resample to 16 kHz. Process each recording independently. Measure the fraction as `(total_samples - speech_samples) / total_samples`, using the actual resampled audio length and the union of detected intervals within that length. This includes the leading and trailing audio as well as gaps between speech intervals. Four seconds of detected speech in a ten-second recording gives 0.6. A nonempty clip with zero detected speech gives 1.0. A zero-duration clip is an input error identifying its path and dataset line.

Proposed detector settings are a speech threshold of 0.5 and a minimum silence duration of 100 ms. Set speech padding and minimum speech duration to zero so the measurement counts the detected boundaries and short replies remain eligible. The model can still miss a short reply. Keep these settings fixed for the first version and use unrounded sample boundaries. [Silero segmentation parameters](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py)

## Configuration and report

Register `NonSpeechRatio` as a `QuantileAspect`. Users enable it in YAML, for example:

```yaml
aspects:
  - name: non_speech_ratio
    quantiles: [0.8]
```

Use the existing quantile and tie rules, group-versus-rest WER comparisons, and error examples. Label the tab “Non-speech ratio” and explain the 0–1 scale and the inclusion of audio before and after speech. Document the optional install and YAML entry together.

## Acceptance

- Known speech intervals covering four of ten seconds yield 0.6, including a case with multiple separated intervals. Full coverage yields 0.0.
- A nonempty clip shorter than one detector window yields a value within 0–1. Any internal padding is excluded from the duration.
- Exercise the local model on WAV and MP3, including stereo and input rates other than 16 kHz. Extending a spoken clip with several seconds of silence increases its measured ratio.
- Running the CLI on the sample dataset with the aspect enabled produces a tab with thresholds, group comparisons, and examples. A config containing only existing aspects runs with the base installation.
