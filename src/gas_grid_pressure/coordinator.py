from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from gas_grid_pressure.dispatch_risk_arbiter.contracts import DispatchDecision
from gas_grid_pressure.dispatch_risk_arbiter.service import DispatchRiskArbiterService
from gas_grid_pressure.district_bias_adjuster.service import DistrictBiasAdjusterService
from gas_grid_pressure.grid_baseline_sqlite.contracts import (
    AuditSampleRecord,
    PolicyParams,
    SegmentPolicyRecord,
)
from gas_grid_pressure.grid_baseline_sqlite.service import GridBaselineStore
from gas_grid_pressure.leak_prob_calibrator.service import LeakProbCalibratorService
from gas_grid_pressure.meter_telemetry_intake.contracts import (
    MeterObservationState,
    NormalizedMeterReading,
    RawMeterFrame,
)
from gas_grid_pressure.meter_telemetry_intake.service import MeterTelemetryIntakeService
from gas_grid_pressure.pressure_drift_watch.contracts import DiurnalBucket
from gas_grid_pressure.pressure_drift_watch.service import PressureDriftWatchService
from gas_grid_pressure.pressure_online_stats.service import PressureOnlineStatsService
from gas_grid_pressure.unit_invariant_scaler.service import UnitInvariantScalerService


def resolve_default_data_dir() -> Path:
    env_dir = os.environ.get("DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "gas_grid_pressure"


def _load_default_config() -> dict[str, Any]:
    candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if candidate.is_file():
        try:
            return json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


class GasGridCoordinator:
    """Orchestrates end-to-end gas pressure intake, baseline stats, calibration, drift, and dispatch."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self._data_dir = Path(data_dir) if data_dir is not None else resolve_default_data_dir()
        self._data_dir.mkdir(parents=True, exist_ok=True)
        cfg = _load_default_config()
        default_policy_cfg = cfg.get("default_policy") or {}
        intake_cfg = cfg.get("intake") or {}
        bias_cfg = cfg.get("bias") or {}
        drift_cfg = cfg.get("drift") or {}

        self._default_policy_params = PolicyParams.from_dict(default_policy_cfg)
        self.store = GridBaselineStore(self._data_dir / "gas_grid_pressure.sqlite3")
        self.intake = MeterTelemetryIntakeService(
            min_physical_pressure_kpa=float(intake_cfg.get("min_physical_pressure_kpa", -5.0)),
            max_physical_pressure_kpa=float(intake_cfg.get("max_physical_pressure_kpa", 1600.0)),
            stuck_flatline_run=int(intake_cfg.get("stuck_flatline_run", 5)),
            sentinel_values=intake_cfg.get("sentinel_values", (-999.0, -999.9, -9999.0, 9999.0, 65535.0, 99999.0)),
        )
        self.online_stats = PressureOnlineStatsService()
        self.scaler = UnitInvariantScalerService()
        self.bias_adjuster = DistrictBiasAdjusterService(
            min_propensity=float(bias_cfg.get("min_propensity", 0.08)),
            max_weight_ratio=float(bias_cfg.get("max_weight_ratio", 12.0)),
            prior_pseudo_count=float(bias_cfg.get("prior_pseudo_count", 8.0)),
        )
        self.calibrator = LeakProbCalibratorService()
        self.drift_watch = PressureDriftWatchService(
            reference_window_size=int(drift_cfg.get("reference_window_size", 48)),
            active_window_size=int(drift_cfg.get("active_window_size", 24)),
            min_samples_per_window=int(drift_cfg.get("min_samples_per_window", 6)),
            histogram_bins=int(drift_cfg.get("histogram_bins", 6)),
        )
        self.arbiter = DispatchRiskArbiterService(self.store)

    def close(self) -> None:
        self.store.close()

    def ensure_policy(self, segment_id: str, params: PolicyParams | None = None) -> SegmentPolicyRecord:
        return self.store.ensure_segment_policy(segment_id, params or self._default_policy_params)

    def get_policy_summary(self, segment_id: str) -> dict[str, Any]:
        policy = self.store.get_segment_policy(segment_id)
        history = self.store.list_policy_history(segment_id)
        epochs = self.store.list_epoch_events(segment_id, limit=20)
        return {
            "policy": policy.to_dict(),
            "history_versions": [
                {
                    "version": h.active_version,
                    "epoch_token": h.epoch_token,
                    "season_tag": h.params.season_tag,
                    "change_note": h.change_note,
                    "rolled_back_from": h.rolled_back_from,
                }
                for h in history
            ],
            "recent_epochs": [
                {
                    "epoch_token": e.epoch_token,
                    "policy_version": e.policy_version,
                    "reason": e.reason,
                    "invalidated_at_ms": e.invalidated_at_ms,
                }
                for e in epochs
            ],
        }

    def update_policy(
        self,
        segment_id: str,
        expected_version: int,
        new_params: PolicyParams,
        change_note: str,
        actor: str = "operator",
    ) -> SegmentPolicyRecord:
        updated = self.store.update_segment_policy(
            segment_id=segment_id,
            expected_version=expected_version,
            new_params=new_params,
            change_note=change_note,
            actor=actor,
        )
        self._invalidate_segment_caches(segment_id)
        return updated

    def rollback_policy(
        self,
        segment_id: str,
        expected_version: int,
        target_version: int,
        reason: str = "operator_rollback",
        actor: str = "operator",
    ) -> SegmentPolicyRecord:
        restored = self.store.rollback_segment_policy(
            segment_id=segment_id,
            expected_version=expected_version,
            target_version=target_version,
            reason=reason,
            actor=actor,
        )
        self._invalidate_segment_caches(segment_id)
        return restored

    def _invalidate_segment_caches(self, segment_id: str) -> None:
        self.scaler.invalidate_segment(segment_id)
        self.calibrator.invalidate_segment(segment_id)
        self.drift_watch.invalidate_segment(segment_id)

    def _audit_records_to_readings(self, records: list[AuditSampleRecord]) -> list[NormalizedMeterReading]:
        out: list[NormalizedMeterReading] = []
        for rec in records:
            out.append(
                NormalizedMeterReading(
                    reading_id=rec.reading_id,
                    segment_id=rec.segment_id,
                    meter_id=f"audit-{rec.segment_id}",
                    district_id=rec.district_id,
                    event_time_ms=rec.event_time_ms,
                    arrival_time_ms=rec.arrival_time_ms,
                    inlet_kpa=None,
                    outlet_kpa=None,
                    pressure_drop_kpa=rec.pressure_drop_kpa,
                    flow_m3h=rec.flow_m3h,
                    meter_state=MeterObservationState(rec.meter_state),
                    quality_reason="reloaded_from_audit",
                    pipe_age_years=20,
                    reporting_propensity=1.0,
                    late_arrival_ms=max(0, rec.arrival_time_ms - rec.event_time_ms),
                    is_late_arrival=False,
                )
            )
        return out

    def process_batch(
        self,
        segment_id: str,
        raw_frames: Iterable[RawMeterFrame],
        *,
        commit_dispatch: bool = True,
        request_key: str | None = None,
    ) -> dict[str, Any]:
        policy = self.ensure_policy(segment_id)
        batch_report = self.intake.ingest_batch(raw_frames)
        segment_readings = [r for r in batch_report.ordered_readings if r.segment_id == segment_id]

        for item in segment_readings:
            self.store.record_sample(
                AuditSampleRecord(
                    reading_id=item.reading_id,
                    segment_id=item.segment_id,
                    district_id=item.district_id,
                    event_time_ms=item.event_time_ms,
                    arrival_time_ms=item.arrival_time_ms,
                    pressure_drop_kpa=item.pressure_drop_kpa,
                    flow_m3h=item.flow_m3h,
                    meter_state=item.meter_state.value,
                )
            )

        observed = [
            r for r in segment_readings
            if r.meter_state == MeterObservationState.OBSERVED and r.pressure_drop_kpa is not None
        ]
        self.online_stats.ingest_readings(observed)
        stats_snap = self.online_stats.get_snapshot(segment_id)
        bias_report = self.bias_adjuster.analyze_districts(observed, prior_snapshot=stats_snap)

        latest_scaled = None
        latest_reading = None
        latest_cal = None
        scaled_count = 0
        ood_count = 0

        for item in observed:
            scaled = self.scaler.scale_reading(policy, item, update_baseline=True, moment_hint=stats_snap)
            self.drift_watch.record_observation(
                policy,
                scaled,
                event_time_ms=item.event_time_ms,
                arrival_time_ms=item.arrival_time_ms,
            )
            residual = self.bias_adjuster.compute_district_residual(item, bias_report)
            stratum = bias_report.strata.get(item.district_id)
            cal = self.calibrator.score_observation(
                policy,
                scaled,
                district_residual_kpa=residual,
                district_summary=stratum,
            )
            scaled_count += 1
            if cal.ood_flag:
                ood_count += 1
            latest_scaled = scaled
            latest_reading = item
            latest_cal = cal

        cutoff_ms = latest_reading.event_time_ms if latest_reading is not None else None
        drift = self.drift_watch.evaluate_as_of(
            policy,
            cutoff_event_ms=cutoff_ms,
            cutoff_arrival_ms=latest_reading.arrival_time_ms if latest_reading is not None else None,
            diurnal_bucket=DiurnalBucket.ALL_HOURS,
        )

        decision: DispatchDecision | None = None
        if latest_cal is not None and latest_reading is not None:
            stratum = bias_report.strata.get(latest_reading.district_id)
            decision = self.arbiter.adjudicate(
                policy,
                latest_cal,
                drift,
                district_summary=stratum,
                pipe_age_years=latest_reading.pipe_age_years,
                request_key=request_key,
                commit_to_ledger=commit_dispatch,
            )

        return {
            "segment_id": segment_id,
            "policy_version": policy.active_version,
            "epoch_token": policy.epoch_token,
            "intake": {
                "accepted": batch_report.accepted_count,
                "missing": batch_report.missing_count,
                "sentinel": batch_report.sentinel_count,
                "duplicates": batch_report.duplicate_count,
                "late_arrivals": batch_report.late_count,
                "watermark_event_ms": batch_report.watermark_event_ms,
            },
            "stats": stats_snap.to_dict(),
            "bias": {
                "global_raw_mean": bias_report.global_raw_mean,
                "global_ipw_mean": bias_report.global_ipw_mean,
                "district_count": len(bias_report.strata),
            },
            "scaled_count": scaled_count,
            "ood_count": ood_count,
            "latest_scaled": None if latest_scaled is None else latest_scaled.to_dict(),
            "latest_calibration": None if latest_cal is None else latest_cal.to_dict(),
            "drift": drift.to_dict(),
            "dispatch": None if decision is None else decision.to_dict(),
        }

    def withdraw_false_alarm_samples(
        self,
        segment_id: str,
        reading_ids: Iterable[str],
        reason: str = "field_false_alarm",
    ) -> dict[str, Any]:
        affected, new_epoch = self.store.withdraw_samples(segment_id, reading_ids, reason=reason)
        policy = self.store.get_segment_policy(segment_id)
        self._invalidate_segment_caches(segment_id)

        active_records = self.store.list_active_samples(segment_id)
        readings = self._audit_records_to_readings(active_records)
        observed = [
            r for r in readings
            if r.meter_state == MeterObservationState.OBSERVED and r.pressure_drop_kpa is not None
        ]
        stats_snap = self.online_stats.rebuild_segment(segment_id, observed)
        bias_report = self.bias_adjuster.analyze_districts(observed, prior_snapshot=stats_snap)

        latest_cal = None
        latest_reading = None
        for item in observed:
            scaled = self.scaler.scale_reading(policy, item, update_baseline=True, moment_hint=stats_snap)
            self.drift_watch.record_observation(
                policy,
                scaled,
                event_time_ms=item.event_time_ms,
                arrival_time_ms=item.arrival_time_ms,
            )
            residual = self.bias_adjuster.compute_district_residual(item, bias_report)
            latest_cal = self.calibrator.score_observation(
                policy,
                scaled,
                district_residual_kpa=residual,
                district_summary=bias_report.strata.get(item.district_id),
            )
            latest_reading = item

        drift = self.drift_watch.evaluate_as_of(policy)
        re_decision = None
        if latest_cal is not None and latest_reading is not None:
            re_decision = self.arbiter.adjudicate(
                policy,
                latest_cal,
                drift,
                district_summary=bias_report.strata.get(latest_reading.district_id),
                pipe_age_years=latest_reading.pipe_age_years,
                request_key=f"recheck-{new_epoch}",
                commit_to_ledger=True,
            )

        return {
            "segment_id": segment_id,
            "withdrawn_count": affected,
            "policy_version": policy.active_version,
            "epoch_token": new_epoch,
            "remaining_observed": len(observed),
            "rebuilt_stats": stats_snap.to_dict(),
            "drift": drift.to_dict(),
            "re_adjudication": None if re_decision is None else re_decision.to_dict(),
        }

    def health_snapshot(self) -> dict[str, Any]:
        snap = self.store.health_snapshot()
        return {
            "ok": True,
            "status": "healthy",
            **snap,
        }
