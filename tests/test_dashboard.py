import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from helpers import ByLine, record
from jinja2 import Environment

from mondegrin.aspects import ReferenceLength
from mondegrin.dashboard import build_data


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.records = [record(i * 2, 1, int(i < 28)) for i in range(1, 29)]
        for row in self.records:
            row.audio = Path(f"{row.line}.wav")
            if row.errors:
                row.prediction = "no"
        self.records[0].audio = Path("a #?%ю.wav")
        self.records[0].prediction = "</script><img src=x>"
        self.data = build_data(
            "data",
            self.records,
            [(a, a.group(self.records)) for a in [ReferenceLength(), ByLine()]],
            0,
            Path("out/report.html"),
        )

    def test_export(self):
        rows = self.data["rows"]
        self.assertEqual([r["line"] for r in rows], [r.line for r in self.records])
        self.assertEqual(sum(r["clip"] is not None for r in rows), 27)
        self.assertTrue(all(len(r["ids"]) == 2 for r in rows))
        self.assertEqual(rows[0]["ids"], [0, 2])
        self.assertEqual(rows[0]["clip"]["url"], "../a%20%23%3F%25%D1%8E.wav")
        self.assertIsNone(rows[-1]["clip"])
        self.assertEqual(rows[1]["clip"]["edits"], [("yes", "no")])

    def test_waveform(self):
        with TemporaryDirectory() as directory:
            row = self.records[0]
            row.audio = Path(directory) / "stereo.wav"
            samples = np.zeros((880, 2))
            samples[9, 1] = -0.5
            samples[879, 0] = 0.125
            sf.write(row.audio, samples, 8000)
            data = build_data("data", [row], [], 0, Path(directory) / "report.html")
            wave = data["rows"][0]["clip"]["waveform"]
            self.assertEqual(wave["duration"], 0.11)
            self.assertEqual(wave["peaks"], [16] + [0] * 86 + [8])

    def test_export_safe_json(self):
        data = Environment().from_string("{{ data|tojson }}").render(data=self.data)
        self.assertNotIn("</script>", data)
        self.assertEqual(
            json.loads(data)["rows"][0]["clip"]["prediction"],
            self.records[0].prediction,
        )
