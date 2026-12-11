# Words per second

## Intent

Let an ASR engineer test whether WER varies with the number of reference words per second of recorded audio. Each measurement describes one whole recording. Silence and pauses count toward its duration.

## Measurement and configuration

Register the YAML name `words_per_second`. Divide `Record.length` (normalized reference word count) by the full duration in seconds, using the same WAV/MP3 duration reader as `AudioLength`. Ten words in a ten-second clip give 1 word/s, regardless of prediction or speaking time. For zero duration, stop analysis with an English error containing the audio path and dataset line. Empty references follow the existing dataset exclusion rule.

Add this entry to the example configuration:

```yaml
- name: words_per_second
  quantiles: [0.2, 0.8]
```

These cutoffs select the low, middle, and high ranges within the supplied dataset. Apply the existing nearest-rank and tie rules to the unrounded measurements. Use the existing group-versus-rest analysis and example selection. The English report identifies the numerator, the units and the inclusion of pauses. Word timestamps and speech activity detection are outside this change.

## Approaches

Chosen: generalize `QuantileLength` into `QuantileAspect`. Each subclass supplies its measurement and description; the shared class assigns groups. A standalone rate aspect would involve less refactoring but duplicate the quantile algorithm. Keep the current YAML names and numerical results for both length aspects. Internal naming and duration helper placement are implementation choices.

## Acceptance

- Two recordings with identical duration and different reference lengths produce the expected rates; changing only the prediction preserves the rate.
- Ties stay together and the zero-duration error identifies the affected input.
- Running the example config on the sample dataset produces all three aspect sections, with rate thresholds in words per second.
