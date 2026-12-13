import unittest
from unittest.mock import Mock, patch

from helpers import fake_model

from mondegrin.audio import MONO_16K
from mondegrin.models.base import Resource
from mondegrin.models.dnsmos import (
    CPU_PROVIDER_NAME,
    DNSMOS,
    GPU_PROVIDER_NAME,
    DNSMOSSettings,
)
from mondegrin.models.registry import REGISTRY, Requirement, build_models


class RegistryTests(unittest.TestCase):
    def test_build_only_requested(self):
        vad = fake_model(MONO_16K, Resource.CPU, frozenset({"speech_activity"}), Mock())
        factory = Mock(return_value=vad)
        with patch.dict(
            REGISTRY, {Requirement.VAD: factory, Requirement.DNSMOS: Mock()}
        ):
            self.assertEqual(build_models([Requirement.VAD] * 2), [vad])
            factory.assert_called_once_with()
            REGISTRY[Requirement.DNSMOS].assert_not_called()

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
        for fields in ({"audio"}, {"unknown"}, {"speech_activity"}):
            with (
                self.subTest(fields=fields),
                patch.dict(
                    REGISTRY,
                    {
                        Requirement.VAD: lambda: fake_model(
                            MONO_16K,
                            Resource.CPU,
                            frozenset({"speech_activity"}),
                            Mock(),
                        ),
                        Requirement.DNSMOS: lambda fields=fields: fake_model(
                            MONO_16K, Resource.GPU, frozenset(fields), Mock()
                        ),
                    },
                ),
                self.assertRaises(ValueError),
            ):
                build_models([Requirement.VAD, Requirement.DNSMOS])
