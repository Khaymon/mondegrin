import json
import tempfile
import unittest
from pathlib import Path
from threading import Event, get_ident
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from helpers import fake_model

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

    def row(self, ref, hyp, audio=None):
        if audio is None:
            audio = f"record-{len(list(self.dataset.parent.glob('record-*.wav')))}.wav"
            self.dataset.with_name(audio).hardlink_to(
                self.dataset.with_name("clip.wav")
            )
        return json.dumps(dict(audio=audio, reference=ref, prediction=hyp))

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
        with patch("mondegrin.models.base.prepare_audio") as read:
            records, excluded = dataset.prepare_records(self.dataset)
            read.assert_not_called()
        self.assertEqual(excluded, 1)
        self.assertEqual(
            [(r.line, r.reference, r.errors) for r in records],
            [(2, "one", 0), (4, "two words", 1)],
        )

    def test_duplicate_paths_report_the_input_line(self):
        self.dataset.write_text(
            self.row("one", "one", "clip.wav") + "\n" + self.row("two", "", "clip.wav")
        )
        with self.assertRaisesRegex(ValueError, "line 2: Duplicate audio path"):
            dataset.prepare_records(self.dataset)

    def test_text_model_receives_each_included_transcript_pair(self):
        worker_threads = []

        class PairModel(TextModel):
            version: ClassVar[str] = "1"
            fields: ClassVar[frozenset[str]] = frozenset({"tag_mentions"})

            def annotate(self, inputs):
                worker_threads.append(get_ident())
                return {
                    "tag_mentions": [
                        {
                            "label": "PERSON",
                            "text": inputs.target,
                            "correct": inputs.target == inputs.prediction,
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
            patch("mondegrin.models.base.prepare_audio") as read,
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

    def test_audio_and_text_annotations_for_unique_paths(self):
        from types import SimpleNamespace

        from mondegrin.aspects import NamedEntityPresence

        self.dataset.write_text(self.row("May", "May") + "\n" + self.row("May", "June"))
        predict = Mock(
            return_value={"speech_activity": {"total_samples": 32, "intervals": []}}
        )
        audio = fake_model(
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
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(
            [r.annotations.audio.speech_activity.total_samples for r in records],
            [32, 32],
        )
        mentions = [r.annotations.text.tag_mentions[0] for r in records]
        self.assertEqual(
            [(m.label, m.correct) for m in mentions], [("DATE", True), ("DATE", False)]
        )
        self.assertEqual(
            NamedEntityPresence(tags=["PERSON", "ORG"])
            .group(records)
            .groups["No detected PERSON, ORG"],
            records,
        )

    def test_cached_audio_and_text_invalidate_independently(self):
        predict = Mock(return_value={"speech_quality_sig": 3.5})
        audio = fake_model(
            MONO_16K, Resource.CPU, frozenset({"speech_quality_sig"}), predict
        )

        class PairModel(TextModel):
            version: ClassVar[str] = "1"
            fields: ClassVar[frozenset[str]] = frozenset({"tag_mentions"})
            annotate = Mock(return_value={"tag_mentions": []})

        def prepare():
            return dataset.prepare_records(
                self.dataset, requirements=[Requirement.DNSMOS, Requirement.NER_TAGGER]
            )

        self.dataset.write_text(self.row("May", "May", "clip.wav"))
        with patch.dict(
            REGISTRY,
            {Requirement.DNSMOS: lambda: audio, Requirement.NER_TAGGER: PairModel},
        ):
            self.assertEqual(prepare(), prepare())
            self.assertEqual(
                (predict.call_count, PairModel.annotate.call_count), (1, 1)
            )
            self.dataset.write_text(self.row("May", "June", "clip.wav"))
            prepare()
            self.assertEqual(
                (predict.call_count, PairModel.annotate.call_count), (1, 2)
            )
            sf.write(self.dataset.with_name("clip.wav"), np.ones(64), 16000)
            with patch("mondegrin.models.base.prepare_audio") as decode:
                prepare()
                decode.assert_not_called()
            self.assertEqual(
                (predict.call_count, PairModel.annotate.call_count), (1, 2)
            )
            self.dataset.write_text(self.row("May", "June"))
            prepare()
            self.assertEqual(
                (predict.call_count, PairModel.annotate.call_count), (2, 3)
            )
            with patch.object(type(audio), "version", "2"):
                prepare()
            self.assertEqual(
                (predict.call_count, PairModel.annotate.call_count), (3, 3)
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

        model = fake_model(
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
        model = fake_model(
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
