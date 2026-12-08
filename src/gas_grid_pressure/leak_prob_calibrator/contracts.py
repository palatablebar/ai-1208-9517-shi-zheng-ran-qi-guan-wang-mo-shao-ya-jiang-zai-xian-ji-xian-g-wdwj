from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class CalibrationError(Exception):
    """Raised when probability calibration inputs or curves are invalid."""


@dataclass(frozen=True)
class CalibrationBin:
    lower_bound: float
    upper_bound: float
    empirical_rate: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeakProbabilityEstimate:
    reading_id: str
    segment_id: str
    policy_version: int
    epoch_token: str
    raw_logit: float
    uncalibrated_prob: float
    calibrated_prob: float
    ood_flag: bool
    ood_distance: float
    ood_reasons: tuple[str, ...]
    confidence_capped: bool
    regime_probabilities: dict[str, float]
    expected_calibration_gap: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ood_reasons"] = list(self.ood_reasons)
        return payload


@dataclass(frozen=True)
class SegmentCalibratorState:
    segment_id: str
    policy_version: int
    epoch_token: str
    bin_count: int
    calibration_samples: int
    ood_reject_count: int
    cache_rebuilds: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
