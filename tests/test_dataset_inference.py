import json
import os
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, Event, get_ident
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from helpers import fake_audio_model
from pydantic import BaseModel, FiniteFloat

from mondegrin import dataset
from mondegrin.models.base import ModelSettings, TextModel
from mondegrin.models.dnsmos import DNSMOSSettings
from mondegrin.models.ner_tagger import NERTaggerOutput
from mondegrin.models.overlap import FRAME_COUNT
from mondegrin.models.registry import REGISTRY, Requirement
from mondegrin.models.vad import SileroVADOutput


class Score(BaseModel):
    speech_quality_sig: FiniteFloat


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

    def test_overlap_shares_one_session_across_two_concurrent_calls(self):
        self.dataset.write_text("\n".join(self.row("one", "one") for _ in range(4)))
        pair = Barrier(2, timeout=5)

        def predict(*args):
            pair.wait()
            return [np.zeros((1, FRAME_COUNT, 7))]

        with (
            patch.dict(
                os.environ,
                MONDEGRIN_OVERLAP_MODEL_PATH=__file__,
                MONDEGRIN_CACHE_PATH=str(self.dataset.with_suffix(".sqlite3")),
                MONDEGRIN_POOL_NUM_WORKERS="4",
            ),
            patch("onnxruntime.InferenceSession") as session,
        ):
            session.return_value.run.side_effect = predict
            for _ in range(2):
                records, _ = dataset.prepare_records(
                    self.dataset, requirements=[Requirement.OVERLAP]
                )
                self.assertEqual(
                    [r.annotations.audio.overlapping_speech_ratio for r in records],
                    [0] * 4,
                )
            session.assert_called_once()
            self.assertEqual(session.return_value.run.call_count, 4)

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
        with patch("mondegrin.audio.sf.read") as read:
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

        class PairModel(TextModel[NERTaggerOutput]):
            settings_type = ModelSettings
            output_type = NERTaggerOutput
            version: ClassVar[str] = "1"

            def __init__(self, settings):
                self.settings = settings

            def run(self, inputs):
                worker_threads.append(get_ident())
                return NERTaggerOutput(
                    tag_mentions=[
                        {
                            "label": "PERSON",
                            "text": inputs.reference,
                            "correct": inputs.reference == inputs.prediction,
                        }
                    ]
                )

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
            patch.dict(
                REGISTRY,
                {Requirement.NER_TAGGER: PairModel},
            ),
            patch("mondegrin.audio.sf.read") as read,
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
        audio = fake_audio_model(SileroVADOutput, predict)
        with (
            patch.dict(REGISTRY, {Requirement.VAD: audio}),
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
            .groups["Not detected"],
            records,
        )

    def test_cache_identity_and_lazy_initialization(self):
        predict = Mock(return_value={"speech_quality_sig": 3.5})
        audio = fake_audio_model(Score, predict)
        requirements = [Requirement.DNSMOS, Requirement.NER_TAGGER]

        def prepare():
            return dataset.prepare_records(self.dataset, requirements=requirements)

        original = self.row("May", "May", "clip.wav")
        self.dataset.write_text(original)
        with (
            patch.dict(REGISTRY, {Requirement.DNSMOS: audio}),
            patch("mondegrin.models.ner_tagger.load_tagger") as load,
        ):
            load.return_value.return_value.ents = []
            initial = prepare()
            sf.write(self.dataset.with_name("clip.wav"), np.ones(64), 16000)
            with (
                patch("mondegrin.audio.sf.read") as decode,
                patch.object(audio, "__init__", return_value=None) as init,
            ):
                self.assertEqual(prepare(), initial)
                decode.assert_not_called()
                init.assert_not_called()
            self.assertEqual((predict.call_count, load.call_count), (1, 1))

            for count, row in enumerate(
                [
                    self.row("May", "June", "clip.wav"),
                    self.row("June", "May", "clip.wav"),
                    self.row("May", "May"),
                ],
                2,
            ):
                self.dataset.write_text(row)
                prepare()
                self.assertEqual((predict.call_count, load.call_count), (count, count))

            self.dataset.write_text("\n" + original)
            prepare()
            self.assertEqual((predict.call_count, load.call_count), (4, 4))
            with patch.object(audio, "version", "2"):
                prepare()
            self.assertEqual((predict.call_count, load.call_count), (5, 4))

    def test_changed_settings_only_invalidate_the_affected_model(self):
        predict = Mock(return_value={"speech_quality_sig": 3.5})
        audio = fake_audio_model(Score, predict, DNSMOSSettings)
        self.dataset.write_text(self.row("May", "May"))
        with (
            patch("mondegrin.models.ner_tagger.load_tagger") as load,
            patch.dict(REGISTRY, {Requirement.DNSMOS: audio}),
            patch.dict(os.environ, MONDEGRIN_DNSMOS_MODEL_PATH=__file__),
        ):
            load.return_value.return_value.ents = []
            for device in ("cpu", "gpu", "cpu"):
                os.environ["MONDEGRIN_DNSMOS_DEVICE"] = device
                dataset.prepare_records(
                    self.dataset,
                    requirements=[Requirement.DNSMOS, Requirement.NER_TAGGER],
                )
        self.assertEqual(predict.call_count, 2)
        load.assert_called_once()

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
            return {"speech_activity": {"total_samples": 32, "intervals": []}}

        model = fake_audio_model(SileroVADOutput, annotate)
        with (
            patch.dict(REGISTRY, {Requirement.VAD: model}),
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
        model = fake_audio_model(
            Score, lambda samples: {"speech_quality_sig": float("nan")}
        )
        with (
            patch.dict(REGISTRY, {Requirement.DNSMOS: model}),
            self.assertRaisesRegex(ValueError, "line 1:"),
        ):
            dataset.prepare_records(self.dataset, requirements=[Requirement.DNSMOS])
