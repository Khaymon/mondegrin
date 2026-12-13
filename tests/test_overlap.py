import unittest
from unittest.mock import Mock

import numpy as np

from mondegrin.audio import MONO_16K
from mondegrin.models.base import AudioModelInput
from mondegrin.models.overlap import OverlapDetector


class DetectorTests(unittest.TestCase):
    def score(self, classes, length):
        detector = object.__new__(OverlapDetector)
        detector.session = Mock()
        detector.session.run.return_value = [np.eye(7)[classes][None]]
        return detector.run(
            AudioModelInput(
                path="test.wav", prepared={MONO_16K: np.zeros(length, dtype=np.float32)}
            )
        )["overlapping_speech_ratio"]

    def test_padding_and_window_boundaries(self):
        for label in range(7):
            classes = np.full(589, label)
            for length in (1, 2000, 160700):
                self.assertEqual(self.score(classes, length), float(label >= 4))

    def test_partial_second_window_uses_its_own_audio(self):
        detector = object.__new__(OverlapDetector)
        detector.session = Mock()

        def predict(outputs, inputs):
            self.assertEqual(outputs, ["logits"])
            chunk = inputs["input_values"][0, 0]
            label = 5 if chunk[0] else 0
            return [np.eye(7)[np.full(589, label)][None]]

        detector.session.run.side_effect = predict
        samples = np.zeros(161000, dtype=np.float32)
        samples[160000:] = 1
        self.assertEqual(
            detector.run(
                AudioModelInput(path="test.wav", prepared={MONO_16K: samples})
            )["overlapping_speech_ratio"],
            1000 / 161000,
        )

    def test_midpoint_between_first_two_centers(self):
        classes = np.zeros(589, dtype=int)
        classes[1] = 4
        self.assertEqual(self.score(classes, 2000), 270 / 2000)
        self.assertEqual(self.score(classes, 700), 70 / 700)
