from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class DispatchArbiterError(Exception):
    """Base error raised during dispatch risk arbitration."""


class VersionMismatchError(DispatchArbiterError):
    """Raised when downstream signals carry inconsistent policy versions or cache epochs."""


class DispatchAction(str, Enum):
    NO_ACTION = "no_action"
    REMOTE_TELEMETRY_VERIFY = "remote_telemetry_verify"
    ROUTINE_PATROL = "routine_patrol"
    URGENT_LEAK_DISPATCH = "urgent_leak_dispatch"


class DispatchSeverity(str, Enum):
    INFO = "info"
    WATCH = "watch"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True)
class DispatchDecision:
    ticket_id: str
    idempotency_key: str
    segment_id: str
    policy_version: int
    epoch_token: str
    action: DispatchAction
    severity: DispatchSeverity
    calibrated_prob: float
    effective_threshold: float
    expected_miss_cost: float
    expected_dispatch_cost: float
    drift_level: str
    drift_index: float
    ood_flag: bool
    replayed_idempotent: bool
    rationale: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action"] = self.action.value
        payload["severity"] = self.severity.value
        return payload
