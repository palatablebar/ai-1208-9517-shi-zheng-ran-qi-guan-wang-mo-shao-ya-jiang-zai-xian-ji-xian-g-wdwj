from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gas_grid_pressure.dispatch_risk_arbiter import (
    DispatchAction,
    DispatchRiskArbiterService,
    DispatchSeverity,
    VersionMismatchError,
)
from gas_grid_pressure.district_bias_adjuster import DistrictStratumSummary
from gas_grid_pressure.grid_baseline_sqlite import GridBaselineStore, PolicyParams, SegmentPolicyRecord
from gas_grid_pressure.leak_prob_calibrator import LeakProbabilityEstimate
from gas_grid_pressure.pressure_drift_watch import DiurnalBucket, DriftAssessment, DriftLevel


def _cal(
    pol: SegmentPolicyRecord,
    *,
    prob: float,
    ood: bool = False,
    reading_id: str = "r-1",
    version_override: int | None = None,
    epoch_override: str | None = None,
) -> LeakProbabilityEstimate:
    return LeakProbabilityEstimate(
        reading_id=reading_id,
        segment_id=pol.segment_id,
        policy_version=pol.active_version if version_override is None else version_override,
        epoch_token=pol.epoch_token if epoch_override is None else epoch_override,
        raw_logit=2.0,
        uncalibrated_prob=prob,
        calibrated_prob=prob,
        ood_flag=ood,
        ood_distance=8.0 if ood else 1.2,
        ood_reasons=("envelope_distance_exceeded",) if ood else (),
        confidence_capped=ood,
        regime_probabilities={"normal_operation": 1.0 - prob, "active_leak": prob},
        expected_calibration_gap=0.05,
    )


def _drift(
    pol: SegmentPolicyRecord,
    *,
    level: DriftLevel = DriftLevel.STABLE,
    index: float = 0.1,
    version_override: int | None = None,
    epoch_override: str | None = None,
) -> DriftAssessment:
    return DriftAssessment(
        segment_id=pol.segment_id,
        policy_version=pol.active_version if version_override is None else version_override,
        epoch_token=pol.epoch_token if epoch_override is None else epoch_override,
        diurnal_bucket=DiurnalBucket.ALL_HOURS,
        level=level,
        drift_index=index,
        quantile_shift=index,
        histogram_divergence=0.02,
        dispersion_ratio=1.0,
        reference_count=12,
        active_count=8,
        degradation_reason="ok",
        cutoff_event_ms=1000,
        cache_rebuilds=1,
    )


class TestDispatchRiskArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = GridBaselineStore(Path(self._tmp.name) / "arbiter.sqlite3")
        self.arbiter = DispatchRiskArbiterService(self.store)
        self.pol = self.store.ensure_segment_policy("SEG-ARB-01", PolicyParams())

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_ood_anomaly_routes_to_remote_telemetry_verify_instead_of_urgent_truck(self) -> None:
        cal = _cal(self.pol, prob=0.52, ood=True, reading_id="r-ood")
        drift = _drift(self.pol, level=DriftLevel.DRIFT_CRITICAL, index=0.9)
        decision = self.arbiter.adjudicate(self.pol, cal, drift)
        self.assertEqual(decision.action, DispatchAction.REMOTE_TELEMETRY_VERIFY)
        self.assertEqual(decision.severity, DispatchSeverity.WATCH)
        self.assertTrue(decision.ood_flag)
        self.assertIn("ood_envelope_intercepted", decision.rationale)

    def test_urgent_leak_dispatch_and_idempotent_replay(self) -> None:
        cal = _cal(self.pol, prob=0.91, ood=False, reading_id="r-urgent")
        drift = _drift(self.pol, level=DriftLevel.DRIFT_CRITICAL, index=0.8)
        first = self.arbiter.adjudicate(self.pol, cal, drift, request_key="evt-100")
        second = self.arbiter.adjudicate(self.pol, cal, drift, request_key="evt-100")
        self.assertEqual(first.action, DispatchAction.URGENT_LEAK_DISPATCH)
        self.assertEqual(first.severity, DispatchSeverity.CRITICAL)
        self.assertFalse(first.replayed_idempotent)
        self.assertTrue(second.replayed_idempotent)
        self.assertEqual(first.ticket_id, second.ticket_id)
        self.assertEqual(len(self.arbiter.list_recent_dispatches("SEG-ARB-01")), 1)

    def test_mixed_policy_version_or_epoch_raises_version_mismatch(self) -> None:
        stale_cal = _cal(self.pol, prob=0.75, epoch_override="ep-stale-old")
        drift = _drift(self.pol)
        with self.assertRaises(VersionMismatchError):
            self.arbiter.adjudicate(self.pol, stale_cal, drift)

        cal = _cal(self.pol, prob=0.75)
        stale_drift = _drift(self.pol, version_override=99)
        with self.assertRaises(VersionMismatchError):
            self.arbiter.adjudicate(self.pol, cal, stale_drift)

    def test_aging_cast_iron_pipe_lowers_threshold_to_prevent_missed_leak(self) -> None:
        # Calibrated probability 0.54 sits just below default 0.58 for new pipe, but triggers patrol for 35-year pipe.
        cal = _cal(self.pol, prob=0.54, reading_id="r-age")
        drift = _drift(self.pol, level=DriftLevel.STABLE, index=0.1)
        new_pipe = self.arbiter.adjudicate(self.pol, cal, drift, pipe_age_years=5, request_key="new-pipe")
        old_pipe = self.arbiter.adjudicate(self.pol, cal, drift, pipe_age_years=35, request_key="old-pipe")
        self.assertEqual(new_pipe.action, DispatchAction.NO_ACTION)
        self.assertEqual(old_pipe.action, DispatchAction.ROUTINE_PATROL)
        self.assertLess(old_pipe.effective_threshold, new_pipe.effective_threshold)

    def test_small_sample_district_dampens_urgent_escalation(self) -> None:
        tiny_district = DistrictStratumSummary(
            district_id="spur-1",
            sample_count=2,
            effective_sample_size=1.8,
            raw_mean_drop=4.5,
            ipw_mean_drop=4.5,
            shrunk_mean_drop=3.6,
            shrinkage_weight=0.2,
            mean_propensity=0.8,
            max_applied_weight=1.25,
            pipe_age_mean=12.0,
            coverage_bias_delta=0.0,
        )
        cal = _cal(self.pol, prob=0.84, reading_id="r-tiny")
        drift = _drift(self.pol, level=DriftLevel.STABLE, index=0.1)
        decision = self.arbiter.adjudicate(
            self.pol, cal, drift, district_summary=tiny_district, pipe_age_years=12, request_key="tiny-check"
        )
        self.assertEqual(decision.action, DispatchAction.ROUTINE_PATROL)

    def test_policy_epoch_advance_allows_fresh_ticket_after_rollback(self) -> None:
        cal1 = _cal(self.pol, prob=0.88, reading_id="r-same")
        drift1 = _drift(self.pol, level=DriftLevel.DRIFT_WARN, index=0.4)
        d1 = self.arbiter.adjudicate(self.pol, cal1, drift1, request_key="anchor-1")

        pol2 = self.store.update_segment_policy(
            "SEG-ARB-01",
            expected_version=self.pol.active_version,
            new_params=PolicyParams(season_tag="summer_valley", dispatch_threshold=0.62, urgent_threshold=0.86),
            change_note="season_switch",
        )
        cal2 = _cal(pol2, prob=0.88, reading_id="r-same")
        drift2 = _drift(pol2, level=DriftLevel.DRIFT_WARN, index=0.4)
        d2 = self.arbiter.adjudicate(pol2, cal2, drift2, request_key="anchor-1")
        self.assertNotEqual(d1.ticket_id, d2.ticket_id)
        self.assertEqual(d2.policy_version, pol2.active_version)


if __name__ == "__main__":
    unittest.main()
