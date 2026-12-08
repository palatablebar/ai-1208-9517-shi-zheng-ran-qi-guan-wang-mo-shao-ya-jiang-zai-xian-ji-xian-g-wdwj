from __future__ import annotations

import hashlib
import json
import time

from gas_grid_pressure.dispatch_risk_arbiter.contracts import (
    DispatchAction,
    DispatchDecision,
    DispatchSeverity,
    VersionMismatchError,
)
from gas_grid_pressure.district_bias_adjuster.contracts import DistrictStratumSummary
from gas_grid_pressure.grid_baseline_sqlite.contracts import (
    DispatchTicketRecord,
    SegmentPolicyRecord,
)
from gas_grid_pressure.grid_baseline_sqlite.service import GridBaselineStore
from gas_grid_pressure.leak_prob_calibrator.contracts import LeakProbabilityEstimate
from gas_grid_pressure.pressure_drift_watch.contracts import DriftAssessment, DriftLevel


def _make_idempotency_key(
    segment_id: str,
    policy_version: int,
    epoch_token: str,
    anchor_id: str,
) -> str:
    raw = f"{segment_id}|v{policy_version}|{epoch_token}|{anchor_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _make_ticket_id(segment_id: str, idempotency_key: str) -> str:
    clean_seg = "".join(ch for ch in segment_id.upper() if ch.isalnum())[:8] or "SEG"
    return f"WO-{clean_seg}-{idempotency_key[:10].upper()}"


class DispatchRiskArbiterService:
    """Arbitrates gas leak patrol dispatch decisions with version checks and idempotent ledger commits."""

    def __init__(self, store: GridBaselineStore) -> None:
        self._store = store

    @staticmethod
    def _validate_consistency(
        policy: SegmentPolicyRecord,
        calibration: LeakProbabilityEstimate,
        drift: DriftAssessment,
    ) -> None:
        if calibration.segment_id != policy.segment_id or drift.segment_id != policy.segment_id:
            raise VersionMismatchError(
                f"Segment mismatch across policy={policy.segment_id}, "
                f"calibration={calibration.segment_id}, drift={drift.segment_id}"
            )
        expected = policy.version_key()
        cal_key = (calibration.policy_version, calibration.epoch_token)
        drift_key = (drift.policy_version, drift.epoch_token)
        if cal_key != expected or drift_key != expected:
            raise VersionMismatchError(
                f"Cross-module version mismatch for {policy.segment_id}: "
                f"policy={expected}, calibration={cal_key}, drift={drift_key}"
            )

    def _compute_effective_threshold(
        self,
        policy: SegmentPolicyRecord,
        drift: DriftAssessment,
        district_summary: DistrictStratumSummary | None,
        pipe_age_years: int,
    ) -> tuple[float, float]:
        params = policy.params
        base_thresh = params.dispatch_threshold
        urgent_thresh = params.urgent_threshold

        # Shift threshold modestly lower for aging cast-iron mains to reduce missed leaks.
        if pipe_age_years >= 30:
            base_thresh -= 0.06
            urgent_thresh -= 0.04
        elif pipe_age_years >= 20:
            base_thresh -= 0.03

        if drift.level == DriftLevel.DRIFT_CRITICAL:
            base_thresh -= 0.05
        elif drift.level == DriftLevel.DRIFT_WARN:
            base_thresh -= 0.02
        elif drift.level == DriftLevel.INSUFFICIENT_DATA:
            base_thresh += 0.04

        if district_summary is not None and district_summary.effective_sample_size < 3.0:
            # Small-sample branch: avoid triggering emergency crew from uncorroborated noise alone.
            urgent_thresh = min(0.94, urgent_thresh + 0.05)

        effective_base = max(0.20, min(0.85, base_thresh))
        effective_urgent = max(effective_base + 0.08, min(0.95, urgent_thresh))
        return (effective_base, effective_urgent)

    def adjudicate(
        self,
        policy: SegmentPolicyRecord,
        calibration: LeakProbabilityEstimate,
        drift: DriftAssessment,
        *,
        district_summary: DistrictStratumSummary | None = None,
        pipe_age_years: int = 15,
        request_key: str | None = None,
        commit_to_ledger: bool = True,
    ) -> DispatchDecision:
        self._validate_consistency(policy, calibration, drift)

        prob = calibration.calibrated_prob
        params = policy.params
        effective_base, effective_urgent = self._compute_effective_threshold(
            policy,
            drift,
            district_summary,
            pipe_age_years,
        )

        expected_miss_cost = prob * params.miss_leak_cost
        expected_dispatch_cost = (1.0 - prob) * params.false_dispatch_cost

        reasons: list[str] = []
        if calibration.ood_flag:
            action = DispatchAction.REMOTE_TELEMETRY_VERIFY
            severity = DispatchSeverity.WATCH
            reasons.append("ood_envelope_intercepted")
            reasons.extend(calibration.ood_reasons)
        elif prob >= effective_urgent:
            action = DispatchAction.URGENT_LEAK_DISPATCH
            severity = DispatchSeverity.CRITICAL
            reasons.append("calibrated_prob_above_urgent_limit")
            if drift.level == DriftLevel.DRIFT_CRITICAL:
                reasons.append("corroborated_by_critical_pressure_drift")
        elif prob >= effective_base or (
            expected_miss_cost > expected_dispatch_cost * 2.2
            and prob >= effective_base * 0.78
            and drift.level in (DriftLevel.DRIFT_WARN, DriftLevel.DRIFT_CRITICAL)
        ):
            action = DispatchAction.ROUTINE_PATROL
            severity = DispatchSeverity.HIGH if drift.level == DriftLevel.DRIFT_CRITICAL else DispatchSeverity.WATCH
            reasons.append("risk_cost_exceeds_patrol_threshold")
        elif drift.level == DriftLevel.DRIFT_CRITICAL:
            action = DispatchAction.REMOTE_TELEMETRY_VERIFY
            severity = DispatchSeverity.WATCH
            reasons.append("critical_drift_without_high_leak_prob")
        else:
            action = DispatchAction.NO_ACTION
            severity = DispatchSeverity.INFO
            reasons.append("within_operational_baseline")

        anchor_id = request_key or calibration.reading_id
        idem_key = _make_idempotency_key(
            policy.segment_id,
            policy.active_version,
            policy.epoch_token,
            anchor_id,
        )
        ticket_id = _make_ticket_id(policy.segment_id, idem_key)
        created_ms = int(time.time() * 1000)
        rationale = ";".join(reasons)

        replayed = False
        if commit_to_ledger:
            snapshot_payload = {
                "reading_id": calibration.reading_id,
                "season_tag": params.season_tag,
                "raw_logit": round(calibration.raw_logit, 6),
                "uncalibrated_prob": round(calibration.uncalibrated_prob, 6),
                "calibrated_prob": round(prob, 6),
                "effective_threshold": round(effective_base, 6),
                "expected_miss_cost": round(expected_miss_cost, 4),
                "expected_dispatch_cost": round(expected_dispatch_cost, 4),
                "drift_level": drift.level.value,
                "drift_index": round(drift.drift_index, 6),
                "ood_reasons": list(calibration.ood_reasons),
                "rationale": rationale,
            }
            record = DispatchTicketRecord(
                idempotency_key=idem_key,
                ticket_id=ticket_id,
                segment_id=policy.segment_id,
                policy_version=policy.active_version,
                epoch_token=policy.epoch_token,
                severity=severity.value,
                action_code=action.value,
                calibrated_prob=prob,
                drift_index=drift.drift_index,
                ood_flag=calibration.ood_flag,
                snapshot_json=json.dumps(snapshot_payload, sort_keys=True),
                created_at_ms=created_ms,
            )
            stored, created = self._store.commit_dispatch_ticket(record)
            replayed = not created
            ticket_id = stored.ticket_id
            action = DispatchAction(stored.action_code)
            severity = DispatchSeverity(stored.severity)
            created_ms = stored.created_at_ms

        return DispatchDecision(
            ticket_id=ticket_id,
            idempotency_key=idem_key,
            segment_id=policy.segment_id,
            policy_version=policy.active_version,
            epoch_token=policy.epoch_token,
            action=action,
            severity=severity,
            calibrated_prob=prob,
            effective_threshold=effective_base,
            expected_miss_cost=expected_miss_cost,
            expected_dispatch_cost=expected_dispatch_cost,
            drift_level=drift.level.value,
            drift_index=drift.drift_index,
            ood_flag=calibration.ood_flag,
            replayed_idempotent=replayed,
            rationale=rationale,
            created_at_ms=created_ms,
        )

    def list_recent_dispatches(
        self,
        segment_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, object]]:
        records = self._store.list_dispatches(segment_id=segment_id, limit=limit)
        return [rec.to_dict() for rec in records]
