import json
import math
import re
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated
from unittest.mock import Mock, patch

from helpers import ByLine, fake_audio_model
from pydantic import Field
from rich.text import Text
from typer.testing import CliRunner

from mondegrin import app
from mondegrin.aspects import NonSpeechRatio, ReferenceLength
from mondegrin.aspects.quantile import CorpusQuantileAspect
from mondegrin.config import AnalysisConfig
from mondegrin.models.dnsmos import DNSMOSOutput
from mondegrin.models.registry import REGISTRY, Requirement
from mondegrin.models.vad import SileroVAD, SileroVADOutput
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

    def payload(self):
        html = self.run_cli()
        return json.loads(
            re.search(
                r'<script id="dataset" type="application/json">(.*?)</script>',
                html,
                re.S,
            )[1]
        )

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
        data = self.payload()
        self.assertEqual(data["aspects"][0]["groupLabel"], "Named entities")
        self.assertEqual(
            data["aspects"][0]["buckets"][0],
            {"label": "Detected", "range": None},
        )
        self.assertEqual([r["ids"][0] for r in data["rows"]], [0, 1])

    @patch("mondegrin.models.ner_tagger.load_tagger")
    def test_custom_ner_tags_apply_to_groups(self, load):
        self.write_dataset([("Alice visited Paris", "Alice visited")])
        self.cfg.write_text("aspects: [{type: named_entity_presence, tags: [GPE]}]")
        load.return_value.return_value.ents = [
            SimpleNamespace(label_="PERSON", start_char=0, end_char=5),
            SimpleNamespace(label_="GPE", start_char=14, end_char=19),
        ]
        data = self.payload()
        self.assertEqual(
            [b["label"] for b in data["aspects"][0]["buckets"]],
            ["Detected", "Not detected"],
        )
        self.assertEqual(data["rows"][0]["ids"], [0])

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
        data = self.payload()
        self.assertEqual(data["excluded"], 1)
        self.assertAlmostEqual(
            data["aspects"][0]["buckets"][-1]["range"]["high"], math.log(5) / 2
        )

    def test_default_quantiles(self):
        settings = AnalysisConfig.from_yaml(
            Path(__file__).resolve().parents[1] / "config.yaml"
        )
        quantitative = [
            a for a in settings.aspects if isinstance(a, CorpusQuantileAspect)
        ]
        self.assertTrue(quantitative)
        for aspect in quantitative:
            self.assertEqual(aspect.quantiles, [i / 10 for i in range(1, 10)])
        self.assertEqual(len(self.payload()["aspects"][0]["buckets"]), 10)

    def test_selected_aspects_share_prepared_speech_activity(self):
        with (
            patch("mondegrin.models.vad.load_silero_vad") as vad,
            patch.object(SileroVAD, "run") as annotate,
        ):
            self.run_cli()
            vad.assert_not_called()
            annotate.return_value = SileroVADOutput(
                speech_activity=SpeechActivity(total_samples=10, intervals=[(1, 5)])
            )
            with (
                patch("mondegrin.AnalysisConfig", ByLineConfig),
                patch.object(ByLine, "requirements", [Requirement.VAD]),
            ):
                for names in (
                    ["reference_length", "by_line"],
                    ["non_speech_ratio", "by_line"],
                ):
                    with self.subTest(names=names):
                        self.cfg.write_text(
                            json.dumps({"aspects": [{"type": name} for name in names]})
                        )
                        data = self.payload()
                        vad.assert_called_once_with(sequence=True)
                        self.assertEqual(annotate.call_count, 36)
                        if "non_speech_ratio" in names:
                            self.assertEqual(
                                data["aspects"][0]["buckets"][0]["range"]["high"], 0.6
                            )

    def test_dnsmos_aspects_share_scores_and_show_metric_cutoffs(self):
        self.cfg.write_text(
            "aspects: [{type: background_noise}, {type: speech_quality}, {type: overall_quality}]"
        )
        annotate = Mock()
        with patch.dict(
            REGISTRY, {Requirement.DNSMOS: fake_audio_model(DNSMOSOutput, annotate)}
        ):
            annotate.return_value = {
                "speech_quality_sig": 3.25,
                "background_noise_bak": 2.75,
                "overall_quality_ovrl": 2.5,
            }
            data = self.payload()
            self.assertEqual(annotate.call_count, 36)
        self.assertEqual(
            [
                (a["buckets"][0]["range"]["unit"], a["buckets"][0]["range"]["high"])
                for a in data["aspects"]
            ],
            [("BAK", 2.75), ("SIG", 3.25), ("OVRL", 2.5)],
        )

    def test_overlapping_speech_report(self):
        from mondegrin.models.overlap import OverlapDetectorOutput

        annotate = Mock()
        with patch.dict(
            REGISTRY,
            {Requirement.OVERLAP: fake_audio_model(OverlapDetectorOutput, annotate)},
        ):
            self.run_cli()
            annotate.assert_not_called()
            self.cfg.write_text("aspects: [{type: overlapping_speech_ratio}]")
            annotate.side_effect = [
                {"overlapping_speech_ratio": i % 2} for i in range(36)
            ]
            data = self.payload()
        self.assertEqual(
            data["aspects"][0]["buckets"],
            [
                {"label": "Detected", "range": None},
                {"label": "Not detected", "range": None},
            ],
        )
        self.assertEqual(
            sorted(row["ids"][0] for row in data["rows"]), [0] * 18 + [1] * 18
        )

    def test_multiple_quantiles_via_yaml(self):
        self.cfg.write_text(
            "aspects: [{type: reference_length, quantiles: [0.2, 0.8]}]"
        )
        data = self.payload()
        self.assertEqual(
            [b["range"]["q1"] for b in data["aspects"][0]["buckets"]], [0.2, 0.8, 1]
        )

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

    def test_registered_aspects_and_all_errors(self):
        self.cfg.write_text("aspects: [{type: by_line}, {type: reference_length}]")
        with patch("mondegrin.AnalysisConfig", ByLineConfig):
            data = self.payload()
            self.assertEqual(data, self.payload())
        self.assertEqual(
            [a["title"] for a in data["aspects"]], ["Lines <test>", "Reference length"]
        )
        rows = data["rows"]
        self.assertEqual(len(rows), 36)
        self.assertEqual(sum(r["words"] for r in rows), 54)
        self.assertEqual(sum(r["errors"] for r in rows), 12)
        self.assertEqual([r["line"] for r in rows if r["clip"]], list(range(3, 37, 3)))
        html = self.out.read_text()
        self.assertNotIn("base64,", html)
        self.assertNotIn("bootstrap", html.lower())

    def test_safe_transcripts(self):
        raw = "</script><img src=x>"
        self.write_dataset([("hello", raw)])
        self.assertEqual(self.payload()["rows"][0]["clip"]["prediction"], raw)
        self.assertNotIn("<img src=x>", self.out.read_text())

    def test_empty_corpus(self):
        self.data.write_text("")
        self.assertEqual(self.payload()["rows"], [])
