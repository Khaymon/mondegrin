import json
import tempfile
import unittest
import wave
from pathlib import Path

from mondegrin.aspects import WordsPerSecond
from mondegrin.dataset import prepare_records


class WordsPerSecondTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_clip(self, name, frames):
        with wave.open(str(self.root / name), "wb") as stream:
            stream.setparams((1, 2, 8000, 0, "NONE", ""))
            stream.writeframes(bytes(2 * frames))

    def records(self, rows):
        path = self.root / "dataset.jsonl"
        path.write_text(
            "\n".join(
                json.dumps(dict(audio=f, reference=r, prediction=p)) for f, r, p in rows
            )
        )
        return prepare_records(path)[0]

    def test_reference_count_divided_by_full_clip_duration(self):
        self.write_clip("long.wav", 10 * 8000)
        self.write_clip("short.wav", 2 * 8000)
        for name, original in [
            ("long2.wav", "long.wav"),
            ("long3.wav", "long.wav"),
            ("short2.wav", "short.wav"),
        ]:
            (self.root / name).hardlink_to(self.root / original)
        five = "one, two three four five!"
        ten = f"{five} {five}"
        records = self.records(
            [
                ("long.wav", ten, ten),
                ("long2.wav", five, five),
                ("long3.wav", ten, ""),
                ("short.wav", "two words", ""),
                ("short2.wav", five, five),
            ]
        )
        aspect = WordsPerSecond(quantiles=[0.2, 0.8])
        self.assertEqual([aspect.measure(r) for r in records], [1, 0.5, 1, 1, 2.5])
        groups = aspect.group(records).groups.values()
        self.assertEqual(
            [[r.line for r in group] for group in groups], [[2], [1, 3, 4], [5]]
        )

    def test_proportional_frame_counts_stay_tied(self):
        self.write_clip("a.wav", 2400)
        self.write_clip("b.wav", 7200)
        records = self.records([("a.wav", "one", ""), ("b.wav", "one two three", "")])
        groups = WordsPerSecond(quantiles=[0.5]).group(records).groups.values()
        self.assertEqual(list(map(len, groups)), [2, 0])

    def test_zero_duration_reports_file_and_dataset_line(self):
        self.write_clip("empty.wav", 0)
        (record,) = self.records([("empty.wav", "hello", "")])
        with self.assertRaises(ValueError) as error:
            WordsPerSecond().group([record])
        self.assertIn(str(record.audio), str(error.exception))
        self.assertIn("line 1", str(error.exception))
