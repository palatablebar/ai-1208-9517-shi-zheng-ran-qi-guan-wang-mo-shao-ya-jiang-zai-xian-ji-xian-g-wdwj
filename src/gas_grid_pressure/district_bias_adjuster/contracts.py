from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class BiasAdjustmentError(Exception):
    """Raised when district coverage adjustment inputs are invalid."""


@dataclass(frozen=True)
class DistrictStratumSummary:
    district_id: str
    sample_count: int
    effective_sample_size: float
    raw_mean_drop: float
    ipw_mean_drop: float
    shrunk_mean_drop: float
    shrinkage_weight: float
    mean_propensity: float
    max_applied_weight: float
    pipe_age_mean: float
    coverage_bias_delta: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CitywideBiasReport:
    global_raw_mean: float
    global_ipw_mean: float
    global_between_variance: float
    total_samples: int
    total_effective_samples: float
    strata: dict[str, DistrictStratumSummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_raw_mean": self.global_raw_mean,
            "global_ipw_mean": self.global_ipw_mean,
            "global_between_variance": self.global_between_variance,
            "total_samples": self.total_samples,
            "total_effective_samples": self.total_effective_samples,
            "strata": {k: v.to_dict() for k, v in self.strata.items()},
        }
