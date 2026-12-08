from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class BaselineStoreError(Exception):
    """Base error raised by the SQLite baseline repository."""


class OptimisticLockError(BaselineStoreError):
    """Raised when an update or rollback targets a stale policy version."""


class PolicyNotFoundError(BaselineStoreError):
    """Raised when a requested gas segment policy does not exist."""


class VersionNotFoundError(BaselineStoreError):
    """Raised when a requested historical policy version is missing."""


@dataclass(frozen=True)
class PolicyParams:
    season_tag: str = "winter_peak"
    nominal_pressure_kpa: float = 3.2
    pressure_span_kpa: float = 0.45
    leak_logit_scale: float = 1.15
    leak_logit_shift: float = -1.65
    ood_distance_limit: float = 6.5
    drift_warn_limit: float = 0.35
    drift_critical_limit: float = 0.65
    dispatch_threshold: float = 0.58
    urgent_threshold: float = 0.82
    miss_leak_cost: float = 420.0
    false_dispatch_cost: float = 35.0

    def __post_init__(self) -> None:
        if not self.season_tag.strip():
            raise ValueError("season_tag must be non-empty")
        if self.pressure_span_kpa <= 0.0:
            raise ValueError("pressure_span_kpa must be positive")
        if self.leak_logit_scale <= 0.0:
            raise ValueError("leak_logit_scale must be positive")
        if self.ood_distance_limit <= 0.0:
            raise ValueError("ood_distance_limit must be positive")
        if not (0.0 < self.drift_warn_limit < self.drift_critical_limit):
            raise ValueError("drift_warn_limit must be strictly between 0 and drift_critical_limit")
        if not (0.0 < self.dispatch_threshold < self.urgent_threshold < 1.0):
            raise ValueError("dispatch thresholds must satisfy 0 < dispatch < urgent < 1")
        if self.miss_leak_cost <= 0.0 or self.false_dispatch_cost <= 0.0:
            raise ValueError("operational costs must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PolicyParams:
        defaults = cls()
        merged = {
            "season_tag": str(payload.get("season_tag", defaults.season_tag)),
            "nominal_pressure_kpa": float(payload.get("nominal_pressure_kpa", defaults.nominal_pressure_kpa)),
            "pressure_span_kpa": float(payload.get("pressure_span_kpa", defaults.pressure_span_kpa)),
            "leak_logit_scale": float(payload.get("leak_logit_scale", defaults.leak_logit_scale)),
            "leak_logit_shift": float(payload.get("leak_logit_shift", defaults.leak_logit_shift)),
            "ood_distance_limit": float(payload.get("ood_distance_limit", defaults.ood_distance_limit)),
            "drift_warn_limit": float(payload.get("drift_warn_limit", defaults.drift_warn_limit)),
            "drift_critical_limit": float(payload.get("drift_critical_limit", defaults.drift_critical_limit)),
            "dispatch_threshold": float(payload.get("dispatch_threshold", defaults.dispatch_threshold)),
            "urgent_threshold": float(payload.get("urgent_threshold", defaults.urgent_threshold)),
            "miss_leak_cost": float(payload.get("miss_leak_cost", defaults.miss_leak_cost)),
            "false_dispatch_cost": float(payload.get("false_dispatch_cost", defaults.false_dispatch_cost)),
        }
        return cls(**merged)


@dataclass(frozen=True)
class SegmentPolicyRecord:
    segment_id: str
    active_version: int
    epoch_token: str
    params: PolicyParams
    updated_at_ms: int
    change_note: str
    rolled_back_from: int | None = None

    def version_key(self) -> tuple[int, str]:
        return (self.active_version, self.epoch_token)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "active_version": self.active_version,
            "epoch_token": self.epoch_token,
            "params": self.params.to_dict(),
            "updated_at_ms": self.updated_at_ms,
            "change_note": self.change_note,
            "rolled_back_from": self.rolled_back_from,
        }


@dataclass(frozen=True)
class EpochEventRecord:
    event_id: int
    segment_id: str
    epoch_token: str
    policy_version: int
    reason: str
    invalidated_at_ms: int


@dataclass(frozen=True)
class AuditSampleRecord:
    reading_id: str
    segment_id: str
    district_id: str
    event_time_ms: int
    arrival_time_ms: int
    pressure_drop_kpa: float | None
    flow_m3h: float | None
    meter_state: str
    withdrawn: bool = False
    withdrawn_reason: str = ""
    recorded_at_ms: int = 0


@dataclass(frozen=True)
class DispatchTicketRecord:
    idempotency_key: str
    ticket_id: str
    segment_id: str
    policy_version: int
    epoch_token: str
    severity: str
    action_code: str
    calibrated_prob: float
    drift_index: float
    ood_flag: bool
    snapshot_json: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
