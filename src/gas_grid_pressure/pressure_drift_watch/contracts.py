from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class DriftWatchError(Exception):
    """Raised on invalid drift monitoring configuration or data."""


class DriftLevel(str, Enum):
    INSUFFICIENT_DATA = "insufficient_data"
    CONSTANT_SIGNAL = "constant_signal"
    STABLE = "stable"
    DRIFT_WARN = "drift_warn"
    DRIFT_CRITICAL = "drift_critical"


class DiurnalBucket(str, Enum):
    DAYTIME_PEAK = "daytime_peak"
    NIGHT_LOW = "night_low"
    ALL_HOURS = "all_hours"


@dataclass(frozen=True)
class DriftPoint:
    reading_id: str
    event_time_ms: int
    arrival_time_ms: int
    value: float
    diurnal_bucket: DiurnalBucket


@dataclass(frozen=True)
class DriftAssessment:
    segment_id: str
    policy_version: int
    epoch_token: str
    diurnal_bucket: DiurnalBucket
    level: DriftLevel
    drift_index: float
    quantile_shift: float
    histogram_divergence: float
    dispersion_ratio: float
    reference_count: int
    active_count: int
    degradation_reason: str
    cutoff_event_ms: int | None
    cache_rebuilds: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["diurnal_bucket"] = self.diurnal_bucket.value
        payload["level"] = self.level.value
        return payload
