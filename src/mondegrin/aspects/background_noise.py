from abc import abstractmethod
from typing import Literal

from mondegrin.aspects.quantile import QuantileAspect
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class DNSMOSAspect(QuantileAspect):
    requirements = [Requirement.DNSMOS]

    @abstractmethod
    def score_for(self, record: Record) -> float | None:
        """Read this aspect’s calibrated score from the prepared recording."""

    def measure(self, record: Record) -> float:
        value = self.score_for(record)
        if value is None:
            raise ValueError(
                f"Missing DNSMOS {self.unit} score for {record.audio} (line {record.line})"
            )
        return value


class BackgroundNoise(DNSMOSAspect):
    type: Literal["background_noise"] = "background_noise"
    title: str = "Background noise"
    unit = "BAK"
    ends = ("Noisier", "Cleaner")

    def score_for(self, record: Record) -> float | None:
        return record.annotations.audio.background_noise_bak


class SpeechQuality(DNSMOSAspect):
    type: Literal["speech_quality"] = "speech_quality"
    title: str = "Speech quality"
    unit = "SIG"
    ends = ("Lower", "Higher")

    def score_for(self, record: Record) -> float | None:
        return record.annotations.audio.speech_quality_sig


class OverallQuality(DNSMOSAspect):
    type: Literal["overall_quality"] = "overall_quality"
    title: str = "Overall quality"
    unit = "OVRL"
    ends = ("Lower", "Higher")

    def score_for(self, record: Record) -> float | None:
        return record.annotations.audio.overall_quality_ovrl
