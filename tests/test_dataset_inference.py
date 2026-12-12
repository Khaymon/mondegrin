import json
import tempfile
import unittest
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from helpers import FakeModel

from mondegrin import dataset
from mondegrin.audio import MONO_16K
from mondegrin.models.base import Resource, TextModel
from mondegrin.models.registry import REGISTRY, Requirement


class AnalysisInferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset = Path(tmp.name, "records.jsonl")
        sf.write(self.dataset.with_name("clip.wav"), np.zeros(32), 16000)

    def row(self, ref, hyp):
        return json.dumps(dict(audio="clip.wav", reference=ref, prediction=hyp))

    def test_records_preserve_input(self):
        self.dataset.write_text(
            "\n".join(
                [
                    "",
                    self.row("one", "one"),
                    self.row("", ""),
                    self.row("two words", "two"),
                ]
            )
        )
        with patch("mondegrin.models.pool.prepare_audio") as read:
            records, excluded = dataset.prepare_records(self.dataset)
            read.assert_not_called()
        self.assertEqual(excluded, 1)
        self.assertEqual(
            [(r.line, r.reference, r.errors) for r in records],
            [(2, "one", 0), (4, "two words", 1)],
        )

    def test_rows_sharing_audio_keep_their_own_transcripts(self):
        self.dataset.write_text(
            self.row("one", "one") + "\n" + self.row("two words", "")
        )
        predict = Mock(
            return_value={"speech_activity": {"total_samples": 32, "intervals": []}}
        )
        model = FakeModel(
            MONO_16K, Resource.CPU, frozenset({"speech_activity"}), predict
        )
        with patch.dict(REGISTRY, {Requirement.VAD: lambda: model}):
            records, _ = dataset.prepare_records(
                self.dataset, requirements=[Requirement.VAD]
            )
        predict.assert_called_once()
        self.assertEqual(
            [(r.reference, r.prediction, r.errors) for r in records],
            [("one", "one", 0), ("two words", "", 2)],
        )
        self.assertEqual(
            [r.annotations.audio.speech_activity.total_samples for r in records],
            [32, 32],
        )

    def test_text_model_receives_each_included_transcript_pair(self):
        worker_threads = []

        class PairModel(TextModel):
            fields = frozenset({"tag_mentions"})

            def annotate(self, target, prediction):
                worker_threads.append(get_ident())
                return {
                    "tag_mentions": [
                        {
                            "label": "PERSON",
                            "text": target,
                            "correct": target == prediction,
                        }
                    ]
                }

        self.dataset.write_text(
            "\n".join(
                [
                    self.row("Alice!", "Alice!"),
                    self.row("", "skip"),
                    self.row("Alice!", "Bob"),
                ]
            )
        )
        with (
            patch.dict(REGISTRY, {Requirement.NER_TAGGER: PairModel}),
            patch("mondegrin.models.pool.prepare_audio") as read,
        ):
            records, excluded = dataset.prepare_records(
                self.dataset, requirements=[Requirement.NER_TAGGER]
            )
        read.assert_not_called()
        self.assertNotIn(get_ident(), worker_threads)
        self.assertEqual(excluded, 1)
        self.assertEqual(
            [
                (r.line, m.text, m.correct)
                for r in records
                for m in r.annotations.text.tag_mentions
            ],
            [(1, "Alice!", True), (3, "Alice!", False)],
        )

    def test_shared_audio_and_per_row_ner_annotations(self):
        from types import SimpleNamespace

        from mondegrin.aspects import NamedEntityPresence

        self.dataset.write_text(self.row("May", "May") + "\n" + self.row("May", "June"))
        predict = Mock(
            return_value={"speech_activity": {"total_samples": 32, "intervals": []}}
        )
        audio = FakeModel(
            MONO_16K, Resource.CPU, frozenset({"speech_activity"}), predict
        )
        with (
            patch.dict(REGISTRY, {Requirement.VAD: lambda: audio}),
            patch("mondegrin.models.ner_tagger.load_tagger") as load,
        ):
            load.return_value.return_value.ents = [
                SimpleNamespace(label_="DATE", start_char=0, end_char=3)
            ]
            records, _ = dataset.prepare_records(
                self.dataset, requirements=[Requirement.VAD, Requirement.NER_TAGGER]
            )
        predict.assert_called_once()
        self.assertEqual(
            [r.annotations.audio.speech_activity.total_samples for r in records],
            [32, 32],
        )
        mentions = [r.annotations.text.tag_mentions[0] for r in records]
        self.assertEqual(
            [(m.label, m.correct) for m in mentions], [("DATE", True), ("DATE", False)]
        )
        self.assertEqual(
            NamedEntityPresence().group(records).groups["No detected name"], records
        )

    def test_earliest_failure(self):
        for model_fails in (False, True):
            with self.subTest(model_fails=model_fails):
                self.check_earliest_failure(model_fails)

    def check_earliest_failure(self, model_fails):
        release = Event()
        self.dataset.write_text("\n" + self.row("one", "") + "\ninvalid")
        parse = dataset._parse_row

        def parse_row(raw, directory):
            if raw == "invalid":
                release.set()
            return parse(raw, directory)

        def annotate(samples):
            self.assertTrue(release.wait(5))
            if model_fails:
                raise ValueError("model failed")
            return {"speech_activity": None}

        model = FakeModel(
            MONO_16K, Resource.CPU, frozenset({"speech_activity"}), annotate
        )
        with (
            patch.dict(REGISTRY, {Requirement.VAD: lambda: model}),
            patch.object(dataset, "_parse_row", parse_row),
            self.assertRaises(ValueError) as error,
        ):
            dataset.prepare_records(self.dataset, requirements=[Requirement.VAD])

        if model_fails:
            self.assertIn("line 2: model failed", str(error.exception))
        else:
            self.assertIn(f"{self.dataset}, line 3:", str(error.exception))
            self.assertIsInstance(error.exception.__cause__, json.JSONDecodeError)

    def test_invalid_score_precedes_later_parse_error(self):
        self.dataset.write_text(self.row("one", "") + "\ninvalid")
        model = FakeModel(
            MONO_16K,
            Resource.CPU,
            frozenset({"speech_quality_sig"}),
            lambda samples: {"speech_quality_sig": float("nan")},
        )
        with (
            patch.dict(REGISTRY, {Requirement.DNSMOS: lambda: model}),
            self.assertRaisesRegex(ValueError, "line 1:"),
        ):
            dataset.prepare_records(self.dataset, requirements=[Requirement.DNSMOS])
