# Overlapping speech ratio

Compare ASR performance across utterances with different amounts of simultaneous speech. Expose `overlapping_speech_ratio` as a configurable quantile aspect.

## Measurement

Divide the duration with at least two active speakers by the full recording duration, including silence. Count each instant once, even with three speakers or overlapping inference windows. A 10-second utterance with 0.2 seconds of overlap scores 0.02. An utterance with no detected overlap scores zero.

## Approaches

Use an overlap-capable segmentation model. Its local speaker activity predictions supply the simultaneous speech duration directly. Full diarization could supply the same measurement but adds speaker identity tracking. A binary presence flag loses the distinction between a brief interjection and sustained cross-talk.

## Integration and reporting

Register the detector as an audio model requirement of the aspect and store its per-recording ratio in the audio annotations. Reuse the existing quantile partition with a default cutoff of 0.8. Scores equal to the cutoff stay in the lower group. If the cutoff is zero, every positive score enters the upper group. If all scores are zero, the upper group is empty.

## Implementation decisions

Select the model checkpoint and inference settings during planning. Verify how its output represents simultaneous speakers and how windowed predictions map to elapsed recording time. Check the duration calculation with brief, sustained, absent and three-speaker overlap, and verify quantile behavior with tied zero scores.
