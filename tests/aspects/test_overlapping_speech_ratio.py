import unittest

from mondegrin.config import AnalysisConfig
from mondegrin.records import Record


class OverlapAspectTests(unittest.TestCase):
    def test_quantile_ties_and_missing_score(self):
        (aspect,) = AnalysisConfig(
            aspects=[{"type": "overlapping_speech_ratio", "quantiles": [0.8]}]
        ).aspects
        records = [
            Record(
                audio="clip.wav",
                line=i + 1,
                reference="a",
                prediction="a",
                length=1,
                errors=0,
            )
            for i in range(5)
        ]
        with self.assertRaisesRegex(ValueError, "clip.wav.*line 1"):
            aspect.measure(records[0])
        for record in records:
            record.annotations.audio.overlapping_speech_ratio = 0
        self.assertEqual(list(map(len, aspect.group(records).groups.values())), [5, 0])
        records[-1].annotations.audio.overlapping_speech_ratio = 0.4
        self.assertEqual(list(map(len, aspect.group(records).groups.values())), [4, 1])
        self.assertEqual(aspect.quantiles, [0.8])
