import unittest
from unittest.mock import Mock, patch

from helpers import fake_audio_model
from pydantic import create_model

from mondegrin.models.base import Resource
from mondegrin.models.dnsmos import (
    CPU_PROVIDER_NAME,
    DNSMOS,
    GPU_PROVIDER_NAME,
    DNSMOSSettings,
)
from mondegrin.models.registry import REGISTRY, Requirement, build_tasks
from mondegrin.models.vad import SileroVADOutput


class RegistryTests(unittest.TestCase):
    def test_build_only_requested(self):
        model = fake_audio_model(SileroVADOutput, Mock())
        with (
            patch.dict(REGISTRY, {Requirement.VAD: model}),
            patch.object(model, "__init__", return_value=None) as init,
            patch.object(DNSMOS, "settings_type") as settings,
        ):
            tasks = build_tasks([Requirement.VAD] * 2, Mock())
            self.assertEqual(len(tasks), 1)
            init.assert_not_called()
            settings.assert_not_called()

    def test_dnsmos_uses_active_provider(self):
        for providers, device in [
            ([CPU_PROVIDER_NAME], Resource.CPU),
            ([GPU_PROVIDER_NAME, CPU_PROVIDER_NAME], Resource.GPU),
        ]:
            with (
                self.subTest(providers=providers),
                patch(
                    "mondegrin.models.dnsmos.ort.get_available_providers",
                    return_value=providers,
                ),
                patch("mondegrin.models.dnsmos.ort.preload_dlls"),
                patch("mondegrin.models.dnsmos.ort.InferenceSession") as session,
            ):
                session.return_value.get_providers.return_value = providers
                model = DNSMOS(
                    DNSMOSSettings(model_path=__file__, device=Resource.AUTO)
                )
                self.assertIs(model.device, device)

    def test_invalid_fields(self):
        for field in ("audio", "unknown", "speech_activity"):
            output = create_model("InvalidOutput", **{field: (float, ...)})
            with (
                self.subTest(field=field),
                patch.dict(
                    REGISTRY, {Requirement.DNSMOS: fake_audio_model(output, Mock())}
                ),
                self.assertRaises(ValueError),
            ):
                build_tasks([Requirement.VAD, Requirement.DNSMOS], Mock())
