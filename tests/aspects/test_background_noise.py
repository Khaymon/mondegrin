import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from mondegrin.models.dnsmos import CPU_PROVIDER_NAME, DNSMOS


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

    def test_requested_cuda_must_be_active(self):
        with (
            patch.dict(
                os.environ,
                MONDEGRIN_DNSMOS_DEVICE="CUDA",
                MONDEGRIN_DNSMOS_MODEL_PATH=__file__,
            ),
            patch(
                "mondegrin.models.dnsmos.ort.get_available_providers",
                return_value=[CPU_PROVIDER_NAME],
            ),
            patch("mondegrin.models.dnsmos.ort.InferenceSession") as session,
            self.assertRaisesRegex(ValueError, "CUDA is unavailable"),
        ):
            session.return_value.get_providers.return_value = [CPU_PROVIDER_NAME]
            DNSMOS()

    def real_scorer(self):
        if not Path(os.environ["MONDEGRIN_DNSMOS_MODEL_PATH"]).expanduser().is_file():
            self.skipTest("DNSMOS integration test requires local weights")
        return DNSMOS()

    def test_short_stereo_and_empty_audio(self):
        scorer = self.real_scorer()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.wav"
            sf.write(path, np.zeros((800, 2)), 8000)
            self.assertTrue(np.isfinite(scorer.score(path)))
            sf.write(path, np.zeros(0), 16000)
            with self.assertRaisesRegex(ValueError, "Zero-duration"):
                scorer.score(path)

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
                    self.assertAlmostEqual(scorer.score(path), expected, places=4)
