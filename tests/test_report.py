import base64
import io
import json
import re
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mondegrin import main
from mondegrin.aspects import ASPECTS
from test_aspects import ByLine


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.data = root / "data.jsonl"
        self.cfg = root / "analysis.yaml"
        self.out = root / "report.html"
        self.wav = root / "clip.wav"
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, 8000, 0, "NONE", ""))
            stream.writeframes(bytes(800))
        rows = []
        for i in range(1, 37):
            ref = "yes" if i % 3 == 0 or i <= 9 else "two words"
            hyp = "no" if i % 3 == 0 else ref
            rows.append(json.dumps(dict(audio="clip.wav", reference=ref, prediction=hyp)))
        self.data.write_text("\n".join(rows))

    def run_cli(self, *args):
        argv = ["mondegrin", "analyze", str(self.data), "-o", str(self.out), *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            main()
        return self.out.read_text()

    def test_default_and_yaml_match(self):
        self.cfg.write_text("aspects: [{name: reference_length, quantiles: [0.25]}]")
        default = self.run_cli()
        self.assertIn("66.67%", default)
        self.assertEqual(self.run_cli("--quantiles", "0.25"), default)
        self.assertEqual(self.run_cli("--config", self.cfg), default)

    def test_multiple_quantiles_via_yaml_and_cli(self):
        self.cfg.write_text("aspects: [{name: reference_length, quantiles: [0.2, 0.8]}]")
        html = self.run_cli("--config", self.cfg)
        self.assertEqual(html, self.run_cli("--quantiles", "0.2", "0.8"))
        self.assertIn("0.8", html)

    def test_validation_precedes_dataset_and_flags_conflict(self):
        self.wav.unlink()
        self.cfg.write_text("aspects: [{name: typo}]")
        for args, hint in [(("--config", self.cfg), "typo"),
                           (("--config", self.cfg, "--quantiles", "0.25"), "--quantiles")]:
            error = io.StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit):
                self.run_cli(*args)
            self.assertIn(hint, error.getvalue())
            self.assertFalse(self.out.exists())

    def test_duplicate_setting_rejected_before_reading_audio(self):
        self.wav.unlink()
        self.cfg.write_text("aspects: [{name: reference_length, quantiles: [0.1], quantiles: [0.2]}]")
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            self.run_cli("--config", self.cfg)
        self.assertIn("duplicate key 'quantiles'", error.getvalue())
        self.assertFalse(self.out.exists())

    def test_registered_aspects_and_standalone_examples(self):
        self.cfg.write_text("aspects: [{name: by_line}, {name: reference_length}]")
        with patch.dict(ASPECTS, by_line=ByLine):
            html = self.run_cli("--config", self.cfg)
            self.assertEqual(html, self.run_cli("--config", self.cfg))
        before, sections = html.split('<section id="aspect-1"', 1)
        self.assertLess(before.index("L ≤ Q(0.25)"), before.index("Group 0"))
        self.assertLess(sections.index("Lines &lt;test&gt;"), sections.index("Reference length"))
        self.assertIn("98.33%", html)
        self.assertEqual(html.count("<audio "), 20)
        lines = re.findall(r"<small>Line (\d+)</small>", html)
        self.assertTrue(all(int(n) % 3 == 0 for n in lines))
        data = self.wav.read_bytes()
        self.wav.unlink()
        encoded = re.search(r'data:audio/wav;base64,([^"]+)', self.out.read_text())[1]
        self.assertEqual(base64.b64decode(encoded), data)

    def test_insufficient_data_still_shows_first_group_examples(self):
        html = self.run_cli("--min-group-size", "50")
        self.assertIn("Insufficient data", html)
        self.assertEqual(html.count("<audio "), 10)

    def test_binary_examples_come_from_worse_second_group(self):
        rows = [(("yes", "yes") if i < 10 else ("two words", "")) for i in range(40)]
        self.data.write_text("\n".join(json.dumps(dict(audio="clip.wav", reference=r, prediction=h))
                                       for r, h in rows))
        html = self.run_cli()
        lines = re.findall(r"<small>Line (\d+)</small>", html)
        self.assertEqual(len(lines), 10)
        self.assertTrue(all(int(n) > 10 for n in lines))
