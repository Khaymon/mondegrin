import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from mondegrin.audio import MONO_16K, prepare_audio
from mondegrin.models.base import AudioModelInput
from mondegrin.models.dnsmos import CPU_PROVIDER_NAME, DNSMOS, DNSMOSSettings


class BackgroundNoiseTests(unittest.TestCase):
    def setUp(self):
        weights = Path(__file__).resolve().parents[2] / "models" / "sig_bak_ovr.onnx"
        self.enterContext(
            patch.dict(
                os.environ,
                MONDEGRIN_DNSMOS_MODEL_PATH=os.getenv(
                    "MONDEGRIN_DNSMOS_MODEL_PATH", str(weights)
                ),
            )
        )

    def test_model_path_required(self):
        del os.environ["MONDEGRIN_DNSMOS_MODEL_PATH"]
        with self.assertRaisesRegex(ValueError, "MONDEGRIN_DNSMOS_MODEL_PATH"):
            DNSMOS()

    def test_requested_gpu_must_be_active(self):
        with (
            patch.dict(
                os.environ,
                MONDEGRIN_DNSMOS_DEVICE="GPU",
                MONDEGRIN_DNSMOS_MODEL_PATH=__file__,
            ),
            patch(
                "mondegrin.models.dnsmos.ort.get_available_providers",
                return_value=[CPU_PROVIDER_NAME],
            ),
            patch("mondegrin.models.dnsmos.ort.InferenceSession") as session,
            self.assertRaisesRegex(ValueError, "GPU is unavailable"),
        ):
            session.return_value.get_providers.return_value = [CPU_PROVIDER_NAME]
            DNSMOS()

    def real_scorer(self):
        if not Path(os.environ["MONDEGRIN_DNSMOS_MODEL_PATH"]).expanduser().is_file():
            self.skipTest("DNSMOS integration test requires local weights")
        return DNSMOS()

    def test_each_window_yields_three_calibrated_scores_in_one_call(self):
        with patch("mondegrin.models.dnsmos.ort.InferenceSession") as session:
            scorer = DNSMOS(
                settings=DNSMOSSettings(model_path=Path(__file__), device="cpu")
            )
        # Eleven seconds yields two overlapping windows with distinct raw scores.
        run = session.return_value.run
        run.side_effect = [[np.array([[1.0, 2.0, 3.0]])], [np.array([[3.0, 4.0, 1.0]])]]
        scores = scorer.annotate(
            AudioModelInput(
                path="test.wav",
                prepared={MONO_16K: np.zeros(11 * 16000, dtype=np.float32)},
            )
        )
        self.assertEqual(run.call_count, 2)
        self.assertAlmostEqual(scores["speech_quality_sig"], 2.02705906)
        self.assertAlmostEqual(scores["background_noise_bak"], 3.11473116)
        self.assertAlmostEqual(scores["overall_quality_ovrl"], 1.93864056)

    def test_invalid_sample_shapes_are_rejected_before_padding(self):
        scorer = object.__new__(DNSMOS)
        with patch("mondegrin.models.dnsmos.np.tile", side_effect=AssertionError):
            for samples in (np.empty(0), np.empty((400, 1))):
                with self.subTest(shape=samples.shape), self.assertRaises(ValueError):
                    scorer.annotate(
                        AudioModelInput(path="test.wav", prepared={MONO_16K: samples})
                    )

    def test_padding_preserves_shared_short_audio(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "short.wav")
            sf.write(path, np.full((800, 2), 0.25), 8000)
            samples = prepare_audio(path, [MONO_16K])[MONO_16K]
        scorer = object.__new__(DNSMOS)
        snapshot = samples.copy()
        with patch.object(scorer, "_score_window", return_value=(1, 2, 3)):
            scorer.annotate(AudioModelInput(path=path, prepared={MONO_16K: samples}))
        self.assertEqual(samples.shape, (1600,))
        np.testing.assert_array_equal(samples, snapshot)

    def test_short_stereo_and_empty_audio(self):
        scorer = self.real_scorer()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.wav"
            sf.write(path, np.zeros((800, 2)), 8000)
            samples = prepare_audio(path, [MONO_16K])[MONO_16K]
            scores = scorer.annotate(
                AudioModelInput(path=path, prepared={MONO_16K: samples})
            )
            self.assertTrue(np.isfinite(list(scores.values())).all())
            sf.write(path, np.zeros(0), 16000)
            with self.assertRaisesRegex(ValueError, "Zero-duration"):
                prepare_audio(path, [MONO_16K])

    def test_matches_upstream_bak_for_repeated_and_multiwindow_audio(self):
        scorer = self.real_scorer()
        # Generated with Microsoft's regular dnsmos_local.py BAK calculation.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tone.wav"
            for duration, expected in [(0.32, 1.6735347), (13, 1.0303405)]:
                with self.subTest(duration=duration):
                    t = np.arange(int(16000 * duration)) / 16000
                    sf.write(
                        path, 0.3 * np.sin(2 * np.pi * 440 * t) * np.exp(-t / 2), 16000
                    )
                    samples = prepare_audio(path, [MONO_16K])[MONO_16K]
                    scores = scorer.annotate(
                        AudioModelInput(path=path, prepared={MONO_16K: samples})
                    )
                    self.assertAlmostEqual(
                        scores["background_noise_bak"], expected, places=4
                    )
