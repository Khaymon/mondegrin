from abc import abstractmethod
from typing import ClassVar, Literal

from pydantic import Field

from mondegrin.aspects.base import Partition
from mondegrin.aspects.quantile import QuantileAspect, Quantiles
from mondegrin.models.registry import Requirement
from mondegrin.records import Record


class DNSMOSAspect(QuantileAspect):
    metric: ClassVar[str]
    requirements = [Requirement.DNSMOS]
    quantiles: Quantiles = Field(default_factory=lambda: [0.2], min_length=1)

    @abstractmethod
    def score_for(self, record: Record) -> float | None:
        """Read this aspect’s calibrated score from the prepared recording."""

    def measure(self, record: Record) -> float:
        value = self.score_for(record)
        if value is None:
            raise ValueError(
                f"Missing DNSMOS {self.metric} score for {record.audio} (line {record.line})"
            )
        return value

    def group(self, records: list[Record]) -> Partition:
        partition = super().group(records)
        if len(self.quantiles) == 1:
            percentile = f"{100 * self.quantiles[0]:g}"
            low, rest = partition.groups.values()
            partition.groups = {
                f"{self.metric} at or below percentile {percentile}": low,
                f"{self.metric} above percentile {percentile}": rest,
            }
        return partition


class BackgroundNoise(DNSMOSAspect):
    type: Literal["background_noise"] = "background_noise"
    title = "Background noise"
    description = "DNSMOS BAK per recording. Lower scores indicate more intrusive background noise."
    metric = "BAK"

    def score_for(self, record: Record) -> float | None:
        return record.annotations.audio.background_noise_bak


class SpeechQuality(DNSMOSAspect):
    type: Literal["speech_quality"] = "speech_quality"
    title = "Speech quality"
    description = (
        "DNSMOS SIG per recording. Lower scores indicate poorer speech signal quality."
    )
    metric = "SIG"

    def score_for(self, record: Record) -> float | None:
        return record.annotations.audio.speech_quality_sig


class OverallQuality(DNSMOSAspect):
    type: Literal["overall_quality"] = "overall_quality"
    title = "Overall quality"
    description = "DNSMOS OVRL per recording. Lower scores indicate poorer overall listening quality."
    metric = "OVRL"

    def score_for(self, record: Record) -> float | None:
        return record.annotations.audio.overall_quality_ovrl
