import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from mondegrin.audio import MONO_16K, AudioFormat, AudioRecording


class AudioTests(unittest.TestCase):
    def test_prepare_shared_mono(self):
        frames = np.arange(1600, dtype=np.float32).reshape(800, 2)
        native = AudioFormat(None, False)
        with patch("mondegrin.audio.sf.read", return_value=(frames, 8000)) as read:
            recording = AudioRecording(Path("stereo.wav"))
            mono = recording.samples(MONO_16K)
            self.assertIs(mono, recording.samples(MONO_16K))
            stereo = recording.samples(native)
        read.assert_called_once()
        self.assertEqual(stereo.shape, (800, 2))
        np.testing.assert_array_equal(mono, resample_poly(frames.mean(axis=1), 2, 1))
        self.assertFalse(mono.flags.writeable)
