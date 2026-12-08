from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class ScalerError(Exception):
    """Raised on invalid segment normalization inputs or configuration."""


@dataclass(frozen=True)
class ScaledObservation:
    reading_id: str
    segment_id: str
    policy_version: int
    epoch_token: str
    raw_drop_kpa: float
    damped_drop_kpa: float
    standardized_drop: float
    policy_deviation_z: float
    robust_dispersion: float
    transient_clipped: bool
    is_constant_baseline: bool
    normalized_flow_ratio: float
    reference_center: float
    reference_scale: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SegmentScalerState:
    segment_id: str
    policy_version: int
    epoch_token: str
    sample_count: int
    center: float
    scale: float
    iqr_scale: float
    is_constant_baseline: bool
    transient_clip_count: int
    cache_hits: int
    cache_rebuilds: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
