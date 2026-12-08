from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class OnlineStatsError(Exception):
    """Raised on invalid statistical accumulator operations."""


@dataclass(frozen=True)
class PartitionStatsState:
    count: int = 0
    anchor: float = 0.0
    mean_offset: float = 0.0
    m2: float = 0.0
    min_value: float | None = None
    max_value: float | None = None
    pair_count: int = 0
    pair_p_anchor: float = 0.0
    pair_p_offset: float = 0.0
    pair_f_anchor: float = 0.0
    pair_f_offset: float = 0.0
    pair_f_m2: float = 0.0
    pair_co_moment: float = 0.0

    @property
    def mean(self) -> float:
        return 0.0 if self.count == 0 else self.anchor + self.mean_offset

    @property
    def population_variance(self) -> float:
        if self.count == 0:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def sample_variance(self) -> float:
        if self.count < 2:
            return 0.0
        return max(0.0, self.m2 / (self.count - 1))

    @property
    def flow_mean(self) -> float:
        return 0.0 if self.pair_count == 0 else self.pair_f_anchor + self.pair_f_offset

    @property
    def flow_variance(self) -> float:
        if self.pair_count == 0:
            return 0.0
        return max(0.0, self.pair_f_m2 / self.pair_count)

    @property
    def covariance_pressure_flow(self) -> float:
        if self.pair_count < 2:
            return 0.0
        return self.pair_co_moment / self.pair_count

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunningMomentSnapshot:
    segment_id: str
    count: int
    mean: float
    population_variance: float
    sample_variance: float
    population_std: float
    sample_std: float
    min_value: float | None
    max_value: float | None
    is_constant_channel: bool
    covariance_pressure_flow: float
    flow_mean: float
    flow_variance: float
    ewma_mean: float
    ewma_std: float
    last_event_time_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
