import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import soundfile as sf

from mondegrin.analysis import Record
from mondegrin.aspects.non_speech_ratio import NonSpeechRatio, non_speech_fraction
from mondegrin.config import load_aspects


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name, "config.yaml")
        self.path.write_text("aspects: [{name: non_speech_ratio, quantiles: [0.8]}]")

    @unittest.skipUnless(find_spec("silero_vad"), "requires the vad extra")
    def test_select_aspect_and_quantile(self):
        aspect, = load_aspects(self.path)
        self.assertIsInstance(aspect, NonSpeechRatio)
        self.assertEqual(aspect.quantiles, [0.8])

    def assert_missing_dependency_hint(self, missing):
        original_import = __import__

        def import_without_dependency(name, *args, **kwargs):
            if name == missing:
                raise ModuleNotFoundError(name, name=name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", import_without_dependency), self.assertRaisesRegex(ValueError, "uv sync --extra vad"):
            load_aspects(self.path)

    def test_missing_extra_has_install_hint(self):
        self.assert_missing_dependency_hint("silero_vad")

    @unittest.skipUnless(find_spec("silero_vad"), "requires Silero to simulate a partial install")
    def test_silero_without_resampler_has_install_hint(self):
        self.assert_missing_dependency_hint("scipy.signal")


class IntervalTests(unittest.TestCase):
    def test_fraction_outside_union_within_recording(self):
        self.assertEqual(non_speech_fraction(10, [(1, 3), (6, 8)]), 0.6)
        self.assertEqual(non_speech_fraction(10, [(9, 20), (-1, 2), (1, 3)]), 0.6)
        self.assertEqual(non_speech_fraction(10, []), 1.0)
        self.assertEqual(non_speech_fraction(10, [(0, 10)]), 0.0)


@unittest.skipUnless(find_spec("silero_vad"), "requires the vad extra")
class DetectorTests(unittest.TestCase):
    def test_detects_no_speech_in_silent_audio(self):
        aspect = NonSpeechRatio()
        with tempfile.TemporaryDirectory() as tmp:
            for name, rate, channels, frames in [
                ("short.wav", 48000, 1, 1),
                ("silent.mp3", 44100, 2, 44100),
                ("silent.wav", 8000, 1, 8000),
            ]:
                with self.subTest(name=name):
                    audio = Path(tmp, name)
                    with sf.SoundFile(audio, "w", rate, channels) as stream:
                        stream.buffer_write(bytes(frames * 2 * channels), dtype="int16")
                    record = Record(audio=audio, line=4, reference="one", prediction="", length=1, errors=1)
                    self.assertEqual(aspect.measure(record), 1.0)

    def test_empty_and_unreadable_audio_identify_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp, "empty.wav")
            record = Record(audio=audio, line=8, reference="one", prediction="", length=1, errors=1)
            with self.assertRaisesRegex(ValueError, r"empty.wav .*line 8"):
                NonSpeechRatio().measure(record)
            with sf.SoundFile(audio, "w", 16000, 1):
                pass
            with self.assertRaisesRegex(ValueError, r"Zero-duration recording: .*empty.wav .*line 8"):
                NonSpeechRatio().measure(record)
