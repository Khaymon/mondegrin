import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from mondegrin.audio import MONO_16K, AudioFormat, prepare_audio


class AudioTests(unittest.TestCase):
    def test_prepare_shared_mono(self):
        frames = np.arange(1600, dtype=np.float32).reshape(800, 2)
        native = AudioFormat(None, False)
        with patch("mondegrin.audio.sf.read", return_value=(frames, 8000)) as read:
            prepared = prepare_audio(Path("stereo.wav"), [MONO_16K, native, MONO_16K])
        read.assert_called_once()
        self.assertEqual(prepared[native].shape, (800, 2))
        np.testing.assert_array_equal(
            prepared[MONO_16K], resample_poly(frames.mean(axis=1), 2, 1)
        )
        self.assertFalse(prepared[MONO_16K].flags.writeable)
