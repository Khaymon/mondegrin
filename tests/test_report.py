import base64
import json
import math
import re
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated
from unittest.mock import patch

from helpers import ByLine
from pydantic import Field
from rich.text import Text
from typer.testing import CliRunner

from mondegrin import app
from mondegrin.aspects import NonSpeechRatio, ReferenceLength
from mondegrin.config import AnalysisConfig
from mondegrin.models.base import Resource
from mondegrin.models.dnsmos import DNSMOS
from mondegrin.models.registry import REGISTRY, Requirement
from mondegrin.models.vad import SileroVAD
from mondegrin.records import SpeechActivity


class ByLineConfig(AnalysisConfig):
    aspects: list[
        Annotated[
            ByLine | ReferenceLength | NonSpeechRatio, Field(discriminator="type")
        ]
    ]


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.data = root / "data.jsonl"
        self.cfg = root / "analysis.yaml"
        self.cfg.write_text("aspects: [{type: reference_length}]")
        self.out = root / "report.html"
        self.wav = root / "clip.wav"
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, 8000, 0, "NONE", ""))
            stream.writeframes(bytes(800))
        rows = []
        for i in range(1, 37):
            ref = "yes" if i % 3 == 0 or i <= 9 else "two words"
            hyp = "no" if i % 3 == 0 else ref
            rows.append((ref, hyp))
        self.write_dataset(rows)

    def write_dataset(self, rows):
        lines = []
        for i, (reference, prediction) in enumerate(rows):
            clip = self.wav.with_name(f"clip-{i}.wav")
            if not clip.exists():
                clip.hardlink_to(self.wav)
            lines.append(
                json.dumps(
                    dict(audio=clip.name, reference=reference, prediction=prediction)
                )
            )
        self.data.write_text("\n".join(lines))

    def invoke_cli(self, *args):
        return CliRunner().invoke(
            app,
            [
                str(self.data),
                "--report-path",
                str(self.out),
                *map(str, args),
            ],
        )

    def run_cli(self, *args):
        result = self.invoke_cli("--config", self.cfg, *args)
        self.assertEqual(result.exit_code, 0, result.output)
        return self.out.read_text()

    @patch("mondegrin.models.ner_tagger.load_tagger")
    def test_name_mention_report(self, load):
        self.write_dataset([("Alice joined AT&T", "Alice joined"), ("hi", "hi")])
        self.cfg.write_text(
            "aspects: [{type: named_entity_presence, tags: [PERSON, ORG]}, {type: reference_length}]"
        )
        entities = [
            SimpleNamespace(label_="PERSON", start_char=0, end_char=5),
            SimpleNamespace(label_="ORG", start_char=13, end_char=17),
        ]
        load.return_value.side_effect = lambda text: SimpleNamespace(
            ents=entities if text == "Alice joined AT&T" else []
        )
        html = self.run_cli()
        self.assertIn("Detected PERSON, ORG", html)
        self.assertIn("1 / 2 (50.00%)", html)
        self.assertEqual(html.count("AT&amp;T · missed"), 1)
        self.assertIn("Alice · correct", html)
        load.return_value.side_effect = [SimpleNamespace(ents=[])] * 2
        with patch("mondegrin.models.ner_tagger.NERTagger.version", "2"):
            self.assertIn("0 / 0 (—)", self.run_cli())

    @patch("mondegrin.models.ner_tagger.load_tagger")
    def test_custom_ner_tags_apply_to_groups_counts_and_examples(self, load):
        self.write_dataset([("Alice visited Paris", "Alice visited")])
        self.cfg.write_text("aspects: [{type: named_entity_presence, tags: [GPE]}]")
        load.return_value.return_value.ents = [
            SimpleNamespace(label_="PERSON", start_char=0, end_char=5),
            SimpleNamespace(label_="GPE", start_char=14, end_char=19),
        ]
        html = self.run_cli()
        self.assertIn("Detected GPE", html)
        self.assertIn("No detected GPE", html)
        self.assertIn("0 / 1 (0.00%)", html)
        self.assertIn("Paris · missed", html)
        self.assertNotIn("Alice · correct", html)

    def test_named_entity_tags_required(self):
        for config in [
            "{type: named_entity_presence}",
            "{type: named_entity_presence, tags: []}",
        ]:
            with self.subTest(config=config):
                self.cfg.write_text(f"aspects: [{config}]")
                result = self.invoke_cli("--config", self.cfg)
                self.assertEqual(result.exit_code, 1)
                self.assertIn("tags", result.output)

    def test_lexical_rarity_report(self):
        self.write_dataset([("a", "a")] * 4 + [("a b", "a"), ("!", "")])
        self.cfg.write_text("aspects: [{type: lexical_rarity}]")
        html = self.run_cli()
        self.assertIn("Lexical rarity", html)
        self.assertIn("IDF", html)
        self.assertIn("Q(0.8) = 0.0", html)
        self.assertIn(f"Q(1) = {math.log(5) / 2}", html)

    def test_reference_length_default_quantile(self):
        default = self.run_cli()
        self.assertIn("66.67%", default)
        self.cfg.write_text("aspects: [{type: reference_length, quantiles: [0.25]}]")
        self.assertEqual(self.run_cli(), default)

    def test_selected_aspects_share_prepared_speech_activity(self):
        with (
            patch("mondegrin.models.vad.load_silero_vad") as vad,
            patch.object(SileroVAD, "annotate") as annotate,
        ):
            self.run_cli()
            vad.assert_not_called()
            annotate.return_value = {
                "speech_activity": SpeechActivity(total_samples=10, intervals=[(1, 5)])
            }
            with (
                patch("mondegrin.AnalysisConfig", ByLineConfig),
                patch.object(ByLine, "requirements", [Requirement.VAD]),
            ):
                for names in (
                    ["reference_length", "by_line"],
                    ["non_speech_ratio", "by_line"],
                ):
                    with self.subTest(names=names):
                        vad.reset_mock()
                        self.cfg.write_text(
                            json.dumps({"aspects": [{"type": name} for name in names]})
                        )
                        html = self.run_cli()
                        vad.assert_called_once_with(sequence=True)
                        self.assertEqual(annotate.call_count, 36)
                        if "non_speech_ratio" in names:
                            self.assertIn("Q(0.25) = 0.6", html)

    def test_dnsmos_aspects_share_scores_and_show_metric_cutoffs(self):
        self.cfg.write_text(
            "aspects: [{type: background_noise}, {type: speech_quality}, {type: overall_quality}]"
        )
        model = object.__new__(DNSMOS)
        model.device = Resource.CPU
        with (
            patch.dict(REGISTRY, {Requirement.DNSMOS: lambda: model}),
            patch.object(model, "annotate") as annotate,
        ):
            annotate.return_value = {
                "speech_quality_sig": 3.25,
                "background_noise_bak": 2.75,
                "overall_quality_ovrl": 2.5,
            }
            html = self.run_cli()
            self.assertEqual(annotate.call_count, 36)
        for metric, score in [("SIG", 3.25), ("BAK", 2.75), ("OVRL", 2.5)]:
            with self.subTest(metric=metric):
                self.assertIn(f"{metric} at or below percentile 20", html)
                self.assertIn(f"Q(0.2) = {score}", html)
                self.assertIn(f"{metric} {score:.2f}", html)
        self.assertIn("12 errors / 54 reference words", html)

    def test_overlapping_speech_report(self):
        from mondegrin.models.overlap import OverlapDetector

        model = object.__new__(OverlapDetector)
        with (
            patch.dict(REGISTRY, {Requirement.OVERLAP: lambda: model}),
            patch.object(model, "annotate") as annotate,
        ):
            self.run_cli()
            annotate.assert_not_called()
            self.cfg.write_text(
                "aspects: [{type: overlapping_speech_ratio, quantiles: [0.5]}]"
            )
            annotate.side_effect = [
                {"overlapping_speech_ratio": i % 2} for i in range(36)
            ]
            html = self.run_cli()
        self.assertIn("Overlapping speech ratio", html)
        self.assertIn("Q(0.5) = 0.0", html)

    def test_multiple_quantiles_via_yaml(self):
        self.cfg.write_text(
            "aspects: [{type: reference_length, quantiles: [0.2, 0.8]}]"
        )
        html = self.run_cli()
        self.assertIn("0.8", html)

    def test_config_required_and_validated_before_dataset(self):
        self.wav.unlink()
        self.cfg.write_text("aspects: [{type: typo}]")
        missing = self.invoke_cli()
        self.assertEqual(missing.exit_code, 2)
        self.assertIn("--config", Text.from_ansi(missing.output).plain)
        invalid = self.invoke_cli("--config", self.cfg)
        self.assertEqual(invalid.exit_code, 1)
        self.assertIn("typo", invalid.output)
        self.assertFalse(self.out.exists())

    def test_registered_aspects_and_standalone_examples(self):
        self.cfg.write_text("aspects: [{type: by_line}, {type: reference_length}]")
        with patch("mondegrin.AnalysisConfig", ByLineConfig):
            html = self.run_cli()
            self.assertEqual(html, self.run_cli())
        before, sections = html.split('<section id="aspect-1"', 1)
        self.assertLess(before.index("[Q(0), Q(0.25)]"), before.index("Group 0"))
        self.assertLess(
            sections.index("Lines &lt;test&gt;"), sections.index("Reference length")
        )
        self.assertIn("98.33%", html)
        self.assertEqual(html.count("<audio "), 20)
        lines = re.findall(r"<small>Line (\d+)</small>", html)
        self.assertTrue(all(int(n) % 3 == 0 for n in lines))
        data = self.wav.read_bytes()
        self.wav.unlink()
        encoded = re.search(r'data:audio/wav;base64,([^"]+)', self.out.read_text())[1]
        self.assertEqual(base64.b64decode(encoded), data)

    def test_summary_ranks_by_edits_across_overlapping_aspects(self):
        # The twelve modulo-three rows include ten short and two long
        # references. The smaller long-reference slice has more edits.
        rows = []
        for i in range(1, 37):
            ref = "one two three four" if i <= 8 else "one"
            hyp = "" if i <= 8 or i % 3 == 0 else ref
            rows.append((ref, hyp))
        self.write_dataset(rows)
        self.cfg.write_text(
            "min_group_size: 2\naspects: [{type: by_line}, {type: reference_length}]"
        )
        with patch("mondegrin.AnalysisConfig", ByLineConfig):
            html = self.run_cli()
        summary = html.split("</ol>", 1)[0]
        self.assertIn("42 errors / 60 reference words", summary)
        self.assertIn("32 of 42 errors", summary)
        self.assertLess(
            summary.index("32 of 42 errors"), summary.index("18 of 42 errors")
        )

    def test_empty_corpus_reports_undefined_wer(self):
        self.data.write_text("")
        html = self.run_cli()
        self.assertIn("Overall WER —", html)
        self.assertNotIn("Groups with higher WER", html)

    def test_all_groups_have_examples_even_without_a_significant_difference(self):
        rows = [
            (text, "")
            for text in ["one", "two words", "three whole words"]
            for _ in range(12)
        ]
        self.write_dataset(rows)
        for minimum in (10, 50):
            with self.subTest(minimum=minimum):
                self.cfg.write_text(
                    f"min_group_size: {minimum}\naspects: [{{type: reference_length, quantiles: [0.2, 0.6]}}]"
                )
                html = self.run_cli()
                self.assertIn(f"Each side needs at least {minimum} recordings", html)
                panel_ids = re.findall(r'<a id="tab-1-group-\d+" href="#([^"]+)"', html)
                self.assertEqual(len(set(panel_ids)), 3)
                for panel_id in panel_ids:
                    self.assertIn(f'<div class="group-examples" id="{panel_id}">', html)
                groups = html.split('<div class="group-examples"')[1:]
                self.assertEqual(len(groups), 3)
                for i, group in enumerate(groups):
                    lines = [
                        int(n) for n in re.findall(r"<small>Line (\d+)</small>", group)
                    ]
                    self.assertEqual(len(set(lines)), 10)
                    self.assertTrue(all(12 * i < n <= 12 * (i + 1) for n in lines))

    def test_binary_examples_come_from_worse_second_group(self):
        self.write_dataset([("yes", "yes")] * 10 + [("two words", "")] * 30)
        html = self.run_cli()
        lines = re.findall(r"<small>Line (\d+)</small>", html)
        self.assertEqual(len(lines), 10)
        self.assertTrue(all(int(n) > 10 for n in lines))
