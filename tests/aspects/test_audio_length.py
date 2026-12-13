import tempfile
import unittest
from pathlib import Path

import soundfile as sf

from mondegrin.config import AnalysisConfig
from mondegrin.records import Record


class AudioLengthTests(unittest.TestCase):
    def test_group_by_duration_across_formats_and_sample_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "analysis.yaml"
            config.write_text(
                "aspects: [{type: audio_length, quantiles: [0.25, 0.75]}]"
            )
            (aspect,) = AnalysisConfig.from_yaml(config).aspects
            records = []
            clips = [
                ("mp3", 16000, 2),
                ("wav", 8000, 1),
                ("wav", 8000, 2),
                ("wav", 16000, 3),
            ]
            for line, (fmt, rate, seconds) in enumerate(clips, 1):
                audio = root / f"{line}.{fmt}"
                with sf.SoundFile(audio, "w", rate, 1) as stream:
                    stream.buffer_write(bytes(seconds * rate * 2), dtype="int16")
                records.append(
                    Record(
                        line=line,
                        audio=audio,
                        reference="same",
                        prediction="same",
                        length=1,
                        errors=0,
                    )
                )

            partition = aspect.group(records)
            self.assertEqual(
                [[r.line for r in group] for group in partition.groups.values()],
                [[2], [1, 3], [4]],
            )
            self.assertEqual(partition.ranges[1].unit, "seconds")
            self.assertEqual(partition.ranges[1].high, 2.0)

            records[0].audio.write_bytes(b"invalid mp3")
            with self.assertRaisesRegex(ValueError, r"1\.mp3 \(line 1\)"):
                aspect.group(records)
