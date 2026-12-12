from pydantic import Field

from mondegrin.analysis import Record, Requirement
from mondegrin.aspects.base import Partition
from mondegrin.aspects.quantile import QuantileAspect, Quantiles


class BackgroundNoise(QuantileAspect):
    title = "Background noise"
    description = "DNSMOS BAK per recording. Lower scores indicate more intrusive background noise."
    requirements = [Requirement.DNSMOS]
    quantiles: Quantiles = Field(default_factory=lambda: [0.2], min_length=1)

    def measure(self, record: Record) -> float:
        if record.background_noise_bak is None:
            raise ValueError(
                f"Missing DNSMOS score for {record.audio} (line {record.line})"
            )
        return record.background_noise_bak

    def group(self, records: list[Record]) -> Partition:
        partition = super().group(records)
        if len(self.quantiles) == 1:
            percentile = f"{100 * self.quantiles[0]:g}"
            low, rest = partition.groups.values()
            partition.groups = {
                f"BAK at or below percentile {percentile}": low,
                f"BAK above percentile {percentile}": rest,
            }
        return partition
