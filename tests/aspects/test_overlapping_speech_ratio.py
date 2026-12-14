import unittest

from helpers import record

from mondegrin.aspects import OverlappingSpeechRatio


class OverlapAspectTests(unittest.TestCase):
    def test_any_positive_overlap_is_detected(self):
        rows = [record(i, 1) for i in range(1, 4)]
        for row, score in zip(rows, [0, 0.00001, 1], strict=True):
            row.annotations.audio.overlapping_speech_ratio = score
        partition = OverlappingSpeechRatio().group(rows)
        self.assertEqual(
            partition.groups, {"Detected": rows[1:], "Not detected": rows[:1]}
        )

    def test_missing_score(self):
        with self.assertRaisesRegex(ValueError, "clip.wav.*line 1"):
            OverlappingSpeechRatio().group([record(1, 1)])

    def test_rejects_quantiles(self):
        with self.assertRaisesRegex(ValueError, "quantiles"):
            OverlappingSpeechRatio(quantiles=[0.8])
