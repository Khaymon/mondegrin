import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from mondegrin.dnsmos import DNSMOS


class BackgroundNoiseTests(unittest.TestCase):
    def test_short_stereo_and_empty_audio(self):
        scorer = DNSMOS()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.wav"
            sf.write(path, np.zeros((800, 2)), 8000)
            self.assertTrue(np.isfinite(scorer.score(path)))
            sf.write(path, np.zeros(0), 16000)
            with self.assertRaisesRegex(ValueError, "Zero-duration"):
                scorer.score(path)

    def test_matches_upstream_bak_for_repeated_and_multiwindow_audio(self):
        scorer = DNSMOS()
        # Generated with Microsoft's regular dnsmos_local.py BAK calculation.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tone.wav"
            for duration, expected in [(0.32, 1.6735347), (13, 1.0303405)]:
                with self.subTest(duration=duration):
                    t = np.arange(int(16000 * duration)) / 16000
                    sf.write(path, 0.3 * np.sin(2 * np.pi * 440 * t) * np.exp(-t / 2), 16000)
                    self.assertAlmostEqual(scorer.score(path), expected, places=4)
