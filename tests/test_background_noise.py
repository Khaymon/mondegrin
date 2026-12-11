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
