from pydantic import Field

from ..analysis import Record, Requirement
from .quantile import QuantileAspect, Quantiles


class BackgroundNoise(QuantileAspect):
    title = "Background noise"
    description = "DNSMOS BAK per recording. Lower scores indicate more intrusive background noise."
    requirements = [Requirement.DNSMOS]
    quantiles: Quantiles = Field(default_factory=lambda: [0.2], min_length=1)

    def measure(self, record: Record) -> float:
        if record.background_noise_bak is None:
            raise ValueError(f"Missing DNSMOS score for {record.audio} (line {record.line})")
        return record.background_noise_bak
