import tempfile
import unittest
from pathlib import Path

import soundfile as sf

from mondegrin.audio import prepare_audio
from mondegrin.models.base import AudioModelInput
from mondegrin.models.vad import SileroVAD


class SileroVADTests(unittest.TestCase):
    def test_detects_no_speech_in_silent_audio(self):
        detector = SileroVAD()
        with tempfile.TemporaryDirectory() as tmp:
            for name, rate, channels, frames, expected_samples in [
                ("short.wav", 48000, 1, 1, 1),
                ("silent.mp3", 44100, 2, 44100, 16000),
                ("silent.wav", 8000, 1, 8000, 16000),
            ]:
                with self.subTest(name=name):
                    audio = Path(tmp, name)
                    with sf.SoundFile(audio, "w", rate, channels) as stream:
                        stream.buffer_write(bytes(frames * 2 * channels), dtype="int16")
                    fmt = detector.audio_format
                    samples = prepare_audio(audio, [fmt])[fmt]
                    activity = detector.annotate(AudioModelInput(samples=samples))[
                        "speech_activity"
                    ]
                    self.assertEqual(activity.total_samples, expected_samples)
                    self.assertEqual(activity.intervals, [])
