from __future__ import annotations

import math
import random
import statistics
import unittest

from gas_grid_pressure.meter_telemetry_intake import (
    MeterObservationState,
    NormalizedMeterReading,
)
from gas_grid_pressure.pressure_online_stats import (
    OnlineStatsError,
    PressureOnlineStatsService,
    SegmentStatsAccumulator,
    merge_partition_states,
)


class TestPressureOnlineStats(unittest.TestCase):
    def test_high_offset_variance_stability_and_zero_variance_guard(self) -> None:
        base = 1e9
        offsets = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        values = [base + d for d in offsets]
        expected_var = statistics.pvariance(offsets)

        svc = PressureOnlineStatsService()
        snap = svc.ingest_values("SEG-HIGH-OFF", values)
        self.assertAlmostEqual(snap.mean, base + 0.45, places=5)
        self.assertAlmostEqual(snap.population_variance, expected_var, places=6)
        self.assertFalse(snap.is_constant_channel)

        # Constant channel must never raise ZeroDivisionError and must report safe z-score 0.0.
        const_snap = svc.ingest_values("SEG-CONST", [3.25] * 25)
        self.assertTrue(const_snap.is_constant_channel)
        self.assertEqual(const_snap.population_variance, 0.0)
        self.assertEqual(const_snap.population_std, 0.0)
        self.assertEqual(svc.safe_z_score("SEG-CONST", 3.25), 0.0)
        self.assertEqual(svc.safe_z_score("SEG-CONST", 9.0), 0.0)

    def test_permutation_order_equivalence(self) -> None:
        rng = random.Random(101)
        values = [1e7 + rng.gauss(3.2, 0.4) for _ in range(80)]
        reversed_vals = list(reversed(values))
        shuffled_vals = list(values)
        rng.shuffle(shuffled_vals)

        svc = PressureOnlineStatsService()
        snap_orig = svc.ingest_values("seg-orig", values)
        snap_rev = svc.ingest_values("seg-rev", reversed_vals)
        snap_shuf = svc.ingest_values("seg-shuf", shuffled_vals)

        for other in (snap_rev, snap_shuf):
            self.assertEqual(snap_orig.count, other.count)
            self.assertAlmostEqual(snap_orig.mean, other.mean, places=6)
            self.assertAlmostEqual(snap_orig.population_variance, other.population_variance, places=7)
            self.assertAlmostEqual(snap_orig.sample_variance, other.sample_variance, places=7)

    def test_arbitrary_chunk_split_merge_equivalence(self) -> None:
        rng = random.Random(202)
        values = [5e8 + rng.uniform(-1.2, 1.2) for _ in range(95)]
        flows = [100.0 + 15.0 * (v - 5e8) + rng.gauss(0.0, 1.5) for v in values]

        svc = PressureOnlineStatsService()
        full_snap = svc.ingest_values("seg-full", values, flows)

        cuts = [0, 1, 5, 19, 44, 45, 73, 95]
        partitions = [
            svc.build_partition(values[a:b], flows[a:b])
            for a, b in zip(cuts[:-1], cuts[1:])
        ]
        merged_snap = svc.merge_partitions_into_segment("seg-merged", partitions)

        self.assertEqual(full_snap.count, merged_snap.count)
        self.assertAlmostEqual(full_snap.mean, merged_snap.mean, places=6)
        self.assertAlmostEqual(full_snap.population_variance, merged_snap.population_variance, places=7)
        self.assertAlmostEqual(full_snap.flow_mean, merged_snap.flow_mean, places=7)
        self.assertAlmostEqual(
            full_snap.covariance_pressure_flow,
            merged_snap.covariance_pressure_flow,
            places=6,
        )

    def test_merge_with_empty_partition_is_identity(self) -> None:
        svc = PressureOnlineStatsService()
        empty = svc.build_partition([])
        non_empty = svc.build_partition([2.5, 3.0, 3.5, 4.0])
        left_merged = merge_partition_states(empty, non_empty)
        right_merged = merge_partition_states(non_empty, empty)
        self.assertEqual(left_merged, non_empty)
        self.assertEqual(right_merged, non_empty)

    def test_ewma_tracks_recent_diurnal_shift_and_ignores_non_observed(self) -> None:
        svc = PressureOnlineStatsService(half_life_ms=600_000)
        readings = [
            NormalizedMeterReading(
                reading_id=f"r-{i}",
                segment_id="SEG-DIURNAL",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=i * 300_000,
                arrival_time_ms=i * 300_000,
                inlet_kpa=28.0,
                outlet_kpa=25.0,
                pressure_drop_kpa=3.0 if i < 10 else 4.2,
                flow_m3h=100.0,
                meter_state=MeterObservationState.OBSERVED,
                quality_reason="ok",
                pipe_age_years=10,
                reporting_propensity=1.0,
                late_arrival_ms=0,
                is_late_arrival=False,
            )
            for i in range(20)
        ]
        readings.append(
            NormalizedMeterReading(
                reading_id="r-bad",
                segment_id="SEG-DIURNAL",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=20 * 300_000,
                arrival_time_ms=20 * 300_000,
                inlet_kpa=None,
                outlet_kpa=None,
                pressure_drop_kpa=9999.0,
                flow_m3h=None,
                meter_state=MeterObservationState.SENSOR_STUCK_SENTINEL,
                quality_reason="sentinel",
                pipe_age_years=10,
                reporting_propensity=1.0,
                late_arrival_ms=0,
                is_late_arrival=False,
            )
        )
        snaps = svc.ingest_readings(readings)
        snap = snaps["SEG-DIURNAL"]
        self.assertEqual(snap.count, 20)
        self.assertAlmostEqual(snap.mean, 3.6, places=6)
        self.assertGreater(snap.ewma_mean, snap.mean)
        self.assertLessEqual(snap.ewma_mean, 4.2)

    def test_non_finite_value_rejected_and_rebuild_clears_removed_outlier(self) -> None:
        acc = SegmentStatsAccumulator("SEG-ERR")
        with self.assertRaises(OnlineStatsError):
            acc.update_scalar(math.nan)

        svc = PressureOnlineStatsService()
        base = [
            NormalizedMeterReading(
                reading_id=f"rb-{i}",
                segment_id="SEG-RB",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=i * 1000,
                arrival_time_ms=i * 1000,
                inlet_kpa=None,
                outlet_kpa=None,
                pressure_drop_kpa=3.0 + (0.1 * i if i < 5 else 25.0),
                flow_m3h=100.0,
                meter_state=MeterObservationState.OBSERVED,
                quality_reason="ok",
                pipe_age_years=10,
                reporting_propensity=1.0,
                late_arrival_ms=0,
                is_late_arrival=False,
            )
            for i in range(6)
        ]
        svc.ingest_readings(base)
        dirty_mean = svc.get_snapshot("SEG-RB").mean
        rebuilt = svc.rebuild_segment("SEG-RB", base[:-1])
        self.assertLess(rebuilt.mean, dirty_mean)
        self.assertAlmostEqual(rebuilt.mean, 3.2, places=6)


if __name__ == "__main__":
    unittest.main()
