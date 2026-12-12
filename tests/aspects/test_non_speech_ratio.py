import json
import tempfile
import unittest
from pathlib import Path

import soundfile as sf

from mondegrin.aspects.non_speech_ratio import NonSpeechRatio, non_speech_fraction
from mondegrin.config import AnalysisConfig
from mondegrin.dataset import prepare_records
from mondegrin.models.registry import Requirement
from mondegrin.records import Record, SpeechActivity


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name, "config.yaml")
        self.path.write_text("aspects: [{type: non_speech_ratio, quantiles: [0.8]}]")

    def test_select_aspect_and_quantile(self):
        (aspect,) = AnalysisConfig.from_yaml(self.path).aspects
        self.assertIsInstance(aspect, NonSpeechRatio)
        self.assertEqual(aspect.quantiles, [0.8])


class IntervalTests(unittest.TestCase):
    def test_fraction_outside_union_within_recording(self):
        self.assertEqual(non_speech_fraction(10, [(1, 3), (6, 8)]), 0.6)
        self.assertEqual(non_speech_fraction(10, [(9, 20), (-1, 2), (1, 3)]), 0.6)
        self.assertEqual(non_speech_fraction(10, []), 1.0)
        self.assertEqual(non_speech_fraction(10, [(0, 10)]), 0.0)


class NonSpeechRatioTests(unittest.TestCase):
    def test_measure_uses_prepared_intervals_without_reading_audio(self):
        record = Record(
            audio=Path("absent.wav"),
            line=1,
            reference="one",
            prediction="",
            length=1,
            errors=1,
        )
        aspect = NonSpeechRatio()
        with self.assertRaisesRegex(ValueError, "Missing VAD annotation"):
            aspect.measure(record)
        record.annotations.audio.speech_activity = SpeechActivity(
            total_samples=10, intervals=[(5, 9)]
        )
        self.assertEqual(aspect.measure(record), 0.6)
        record.annotations.audio.speech_activity = SpeechActivity(
            total_samples=10, intervals=[]
        )
        self.assertEqual(aspect.measure(record), 1.0)

    def test_empty_and_unreadable_audio_identify_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp, "empty.wav")
            dataset = Path(tmp, "dataset.jsonl")
            dataset.write_text(
                json.dumps(dict(audio=audio.name, reference="one", prediction=""))
            )
            with self.assertRaisesRegex(ValueError, r"line 1: .*empty.wav"):
                prepare_records(dataset, requirements=[Requirement.VAD])
            with sf.SoundFile(audio, "w", 16000, 1):
                pass
            with self.assertRaisesRegex(
                ValueError, r"line 1: Zero-duration recording: .*empty.wav"
            ):
                prepare_records(dataset, requirements=[Requirement.VAD])
