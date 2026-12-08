from __future__ import annotations

import math
import unittest

from gas_grid_pressure.grid_baseline_sqlite import PolicyParams, SegmentPolicyRecord
from gas_grid_pressure.pressure_drift_watch import (
    DiurnalBucket,
    DriftLevel,
    DriftPoint,
    DriftWatchError,
    PressureDriftWatchService,
    classify_diurnal_bucket,
)
from gas_grid_pressure.unit_invariant_scaler import ScaledObservation


def _pol(version: int = 1, epoch: str = "ep-1") -> SegmentPolicyRecord:
    return SegmentPolicyRecord(
        segment_id="SEG-DRIFT",
        active_version=version,
        epoch_token=epoch,
        params=PolicyParams(drift_warn_limit=0.35, drift_critical_limit=0.65),
        updated_at_ms=1000,
        change_note="test",
    )


def _scaled(pol: SegmentPolicyRecord, rid: str, z: float) -> ScaledObservation:
    return ScaledObservation(
        reading_id=rid,
        segment_id=pol.segment_id,
        policy_version=pol.active_version,
        epoch_token=pol.epoch_token,
        raw_drop_kpa=3.2 + 0.4 * z,
        damped_drop_kpa=3.2 + 0.4 * z,
        standardized_drop=z,
        policy_deviation_z=z,
        robust_dispersion=0.4,
        transient_clipped=False,
        is_constant_baseline=False,
        normalized_flow_ratio=1.0,
        reference_center=3.2,
        reference_scale=0.4,
    )


class TestPressureDriftWatch(unittest.TestCase):
    def test_empty_and_underpopulated_windows_degrade_safely(self) -> None:
        svc = PressureDriftWatchService(min_samples_per_window=6)
        pol = _pol()
        empty = svc.evaluate_windows(pol, [], [])
        self.assertEqual(empty.level, DriftLevel.INSUFFICIENT_DATA)
        self.assertEqual(empty.degradation_reason, "empty_window")
        self.assertEqual(empty.drift_index, 0.0)

        sparse = svc.evaluate_windows(pol, [0.1, 0.2, 0.3], [0.2, 0.4])
        self.assertEqual(sparse.level, DriftLevel.INSUFFICIENT_DATA)
        self.assertEqual(sparse.degradation_reason, "below_min_window_samples")

    def test_zero_variance_stationary_and_one_sided_windows_stay_finite(self) -> None:
        svc = PressureDriftWatchService(min_samples_per_window=6)
        pol = _pol()
        stationary = svc.evaluate_windows(pol, [0.0] * 10, [0.0] * 10)
        self.assertEqual(stationary.level, DriftLevel.CONSTANT_SIGNAL)
        self.assertEqual(stationary.drift_index, 0.0)

        step_const = svc.evaluate_windows(pol, [0.0] * 10, [2.0] * 10)
        self.assertEqual(step_const.level, DriftLevel.DRIFT_CRITICAL)
        self.assertTrue(math.isfinite(step_const.drift_index))

        all_neg = svc.evaluate_windows(
            pol,
            [-2.4, -2.2, -2.0, -1.8, -2.1, -1.9, -2.3],
            [-2.5, -2.1, -2.0, -1.9, -2.2, -2.0, -2.1],
        )
        self.assertEqual(all_neg.degradation_reason, "one_sided_residual_window")
        self.assertTrue(math.isfinite(all_neg.drift_index))
        self.assertTrue(math.isfinite(all_neg.histogram_divergence))

    def test_causal_event_time_cutoff_blocks_future_late_arrival_leakage(self) -> None:
        svc = PressureDriftWatchService(min_samples_per_window=6, reference_window_size=12, active_window_size=8)
        pol = _pol()
        base = 1_733_600_000_000
        # Reference + active normal readings arriving on time before t = base + 20 min.
        for i in range(18):
            ts = base + i * 60_000
            svc.record_observation(pol, _scaled(pol, f"ok-{i}", 0.1 * ((i % 3) - 1)), event_time_ms=ts, arrival_time_ms=ts + 1000)

        # Late-arriving severe anomaly whose event_time is earlier (i=15) but arrival_time is much later (+1 hour).
        for j in range(6):
            ev = base + (14 + j) * 60_000
            arr = base + 3_600_000 + j * 1000
            svc.record_observation(pol, _scaled(pol, f"late-spike-{j}", 4.5 + 0.1 * j), event_time_ms=ev, arrival_time_ms=arr)

        # Evaluating causally at t = base + 20 min MUST NOT see late-arriving spikes!
        early = svc.evaluate_as_of(pol, cutoff_event_ms=base + 20 * 60_000)
        self.assertEqual(early.level, DriftLevel.STABLE)

        # Once arrival cutoff includes the late batch, drift becomes critical.
        late = svc.evaluate_as_of(
            pol,
            cutoff_event_ms=base + 20 * 60_000,
            cutoff_arrival_ms=base + 3_700_000,
        )
        self.assertIn(late.level, (DriftLevel.DRIFT_WARN, DriftLevel.DRIFT_CRITICAL))
        self.assertGreater(late.drift_index, early.drift_index)

    def test_diurnal_bucket_classification_and_shift_detection(self) -> None:
        day_ts = 1_733_659_200_000  # 2024-12-08 12:00:00 UTC
        night_ts = 1_733_623_200_000  # 2024-12-08 02:00:00 UTC
        self.assertEqual(classify_diurnal_bucket(day_ts), DiurnalBucket.DAYTIME_PEAK)
        self.assertEqual(classify_diurnal_bucket(night_ts), DiurnalBucket.NIGHT_LOW)

        svc = PressureDriftWatchService(min_samples_per_window=6)
        pol = _pol()
        pts = [
            DriftPoint(f"d-ref-{i}", day_ts + i * 60_000, day_ts + i * 60_000, -0.2 + 0.08 * (i % 5), DiurnalBucket.DAYTIME_PEAK)
            for i in range(12)
        ] + [
            DriftPoint(f"d-act-{i}", day_ts + (20 + i) * 60_000, day_ts + (20 + i) * 60_000, 2.2 + 0.1 * (i % 4), DiurnalBucket.DAYTIME_PEAK)
            for i in range(8)
        ]
        svc.record_points(pol, pts)
        assessment = svc.evaluate_as_of(pol, diurnal_bucket=DiurnalBucket.DAYTIME_PEAK)
        self.assertEqual(assessment.diurnal_bucket, DiurnalBucket.DAYTIME_PEAK)
        self.assertEqual(assessment.level, DriftLevel.DRIFT_CRITICAL)

    def test_policy_version_switch_clears_stale_drift_buffer(self) -> None:
        svc = PressureDriftWatchService(min_samples_per_window=6)
        pol1 = _pol(version=1, epoch="ep-v1")
        for i in range(16):
            svc.record_observation(pol1, _scaled(pol1, f"p1-{i}", 0.05 * i), event_time_ms=i * 60_000, arrival_time_ms=i * 60_000)
        a1 = svc.evaluate_as_of(pol1)
        self.assertEqual(a1.cache_rebuilds, 1)
        self.assertGreaterEqual(a1.reference_count, 6)

        pol2 = _pol(version=2, epoch="ep-v2")
        a2 = svc.evaluate_as_of(pol2)
        self.assertEqual(a2.cache_rebuilds, 2)
        self.assertEqual(a2.level, DriftLevel.INSUFFICIENT_DATA)
        self.assertEqual(a2.reference_count, 0)

    def test_stale_observation_version_rejected(self) -> None:
        svc = PressureDriftWatchService()
        pol1 = _pol(version=1, epoch="ep-1")
        pol2 = _pol(version=2, epoch="ep-2")
        stale_obs = _scaled(pol1, "stale-1", 0.5)
        with self.assertRaises(DriftWatchError):
            svc.record_observation(pol2, stale_obs, event_time_ms=1000, arrival_time_ms=1000)


if __name__ == "__main__":
    unittest.main()
