import unittest
from unittest.mock import Mock, patch

from mondegrin.audio import MONO_16K
from mondegrin.models.registry import REGISTRY, Adapter, Requirement, build_adapters


class RegistryTests(unittest.TestCase):
    def test_build_only_requested(self):
        vad = Adapter(MONO_16K, "cpu", frozenset({"speech_activity"}), Mock())
        factory = Mock(return_value=vad)
        with patch.dict(
            REGISTRY, {Requirement.VAD: factory, Requirement.DNSMOS: Mock()}
        ):
            self.assertEqual(build_adapters([Requirement.VAD] * 2), [vad])
            factory.assert_called_once_with()
            REGISTRY[Requirement.DNSMOS].assert_not_called()

    def test_dnsmos_uses_active_provider(self):
        for providers, resource in [
            (["CPUExecutionProvider"], "cpu"),
            (["CUDAExecutionProvider", "CPUExecutionProvider"], "gpu"),
        ]:
            with (
                self.subTest(providers=providers),
                patch("mondegrin.models.registry.DNSMOS") as factory,
            ):
                factory.return_value.session.get_providers.return_value = providers
                (adapter,) = build_adapters([Requirement.DNSMOS])
                self.assertEqual(adapter.resource, resource)

    def test_invalid_fields(self):
        for fields in ({"audio"}, {"unknown"}, {"speech_activity"}):
            with (
                self.subTest(fields=fields),
                patch.dict(
                    REGISTRY,
                    {
                        Requirement.VAD: lambda: Adapter(
                            MONO_16K, "cpu", frozenset({"speech_activity"}), Mock()
                        ),
                        Requirement.DNSMOS: lambda fields=fields: Adapter(
                            MONO_16K, "gpu", frozenset(fields), Mock()
                        ),
                    },
                ),
                self.assertRaises(ValueError),
            ):
                build_adapters(list(Requirement))
