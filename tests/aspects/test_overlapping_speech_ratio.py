import unittest

from helpers import record

from mondegrin.aspects import OverlappingSpeechRatio


class OverlapAspectTests(unittest.TestCase):
    def test_fixed_duration_bands_include_upper_boundary(self):
        scores = [0] * 20 + [0.1, 0.10001, 0.25, 0.3, 0.9, 1]
        rows = [record(i, 1) for i in range(1, len(scores) + 1)]
        for row, score in zip(rows, scores, strict=True):
            row.annotations.audio.overlapping_speech_ratio = score
        partition = OverlappingSpeechRatio().group(rows)
        partition.check_membership(rows)
        self.assertEqual(
            list(map(len, partition.groups.values())), [21, 1, 2, 0, 0, 0, 0, 0, 1, 1]
        )
        self.assertEqual(partition.groups["20–30%"], rows[22:24])

    def test_missing_score(self):
        with self.assertRaisesRegex(ValueError, "clip.wav.*line 1"):
            OverlappingSpeechRatio().group([record(1, 1)])

    def test_rejects_quantiles(self):
        with self.assertRaisesRegex(ValueError, "quantiles"):
            OverlappingSpeechRatio(quantiles=[0.8])
