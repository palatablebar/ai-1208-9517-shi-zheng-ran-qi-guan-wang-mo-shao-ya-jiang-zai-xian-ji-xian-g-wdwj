from __future__ import annotations

import unittest

from gas_grid_pressure.district_bias_adjuster import (
    BiasAdjustmentError,
    DistrictBiasAdjusterService,
)
from gas_grid_pressure.meter_telemetry_intake import (
    MeterObservationState,
    NormalizedMeterReading,
)


def _obs(
    rid: str,
    district_id: str,
    drop: float,
    propensity: float,
    age: int = 15,
    state: MeterObservationState = MeterObservationState.OBSERVED,
) -> NormalizedMeterReading:
    return NormalizedMeterReading(
        reading_id=rid,
        segment_id="SEG-D1",
        meter_id=f"M-{district_id}",
        district_id=district_id,
        event_time_ms=1000,
        arrival_time_ms=1000,
        inlet_kpa=25.0 + drop,
        outlet_kpa=25.0,
        pressure_drop_kpa=drop if state == MeterObservationState.OBSERVED else None,
        flow_m3h=100.0,
        meter_state=state,
        quality_reason="ok",
        pipe_age_years=age,
        reporting_propensity=propensity,
        late_arrival_ms=0,
        is_late_arrival=False,
    )


class TestDistrictBiasAdjuster(unittest.TestCase):
    def test_inverse_propensity_corrects_under_sampled_old_pipe_selection_bias(self) -> None:
        svc = DistrictBiasAdjusterService(min_propensity=0.08, max_weight_ratio=12.0)
        readings: list[NormalizedMeterReading] = []
        # New district has high reporting coverage (p=0.95) and low pressure drop (2.2 kPa).
        for i in range(40):
            readings.append(_obs(f"new-{i}", "new-smart", 2.2, propensity=0.95, age=6))
        # Old cast-iron district has sparse reporting (p=0.15) and elevated pressure drop (4.6 kPa).
        for i in range(6):
            readings.append(_obs(f"old-{i}", "old-iron", 4.6, propensity=0.15, age=35))

        report = svc.analyze_districts(readings)
        # Raw mean is pulled heavily toward 2.2; IPW mean recovers closer to the balanced mean (3.4).
        self.assertLess(report.global_raw_mean, 2.6)
        self.assertGreater(report.global_ipw_mean, report.global_raw_mean + 0.6)
        self.assertAlmostEqual(report.global_ipw_mean, 3.38, delta=0.15)

    def test_small_sample_branch_shrinks_toward_global_prior(self) -> None:
        svc = DistrictBiasAdjusterService(prior_pseudo_count=10.0)
        readings: list[NormalizedMeterReading] = []
        for i in range(60):
            readings.append(_obs(f"trunk-{i}", "trunk-west", 3.0 + 0.05 * (i % 3), propensity=0.9))
        for i in range(40):
            readings.append(_obs(f"mid-{i}", "mid-east", 3.2 + 0.05 * (i % 3), propensity=0.9))
        # Tiny terminal spur with only 2 noisy high readings.
        readings.append(_obs("spur-1", "tiny-spur", 5.8, propensity=0.8))
        readings.append(_obs("spur-2", "tiny-spur", 5.4, propensity=0.8))

        report = svc.analyze_districts(readings)
        trunk = report.strata["trunk-west"]
        spur = report.strata["tiny-spur"]
        self.assertGreater(trunk.shrinkage_weight, 0.80)
        self.assertLess(spur.shrinkage_weight, 0.35)
        self.assertLess(spur.shrunk_mean_drop, spur.ipw_mean_drop - 1.0)
        self.assertGreater(spur.shrunk_mean_drop, report.global_ipw_mean)

    def test_extreme_low_propensity_weight_stabilized_against_variance_explosion(self) -> None:
        svc = DistrictBiasAdjusterService(min_propensity=0.10, max_weight_ratio=5.0)
        readings = [_obs(f"n-{i}", "d-a", 3.0, propensity=0.95) for i in range(10)]
        readings.append(_obs("rare-1", "d-rare", 6.0, propensity=0.001))

        report = svc.analyze_districts(readings)
        rare = report.strata["d-rare"]
        self.assertLessEqual(rare.max_applied_weight, 5.5)
        self.assertGreater(report.total_effective_samples, 5.0)

    def test_sentinel_and_missing_readings_excluded_from_strata(self) -> None:
        svc = DistrictBiasAdjusterService()
        readings = [
            _obs("v1", "d-1", 3.1, 0.9),
            _obs("v2", "d-1", 3.3, 0.9),
            _obs("m1", "d-1", 9999.0, 0.9, state=MeterObservationState.MISSING_NOT_MEASURED),
            _obs("s1", "d-1", -999.0, 0.9, state=MeterObservationState.SENSOR_STUCK_SENTINEL),
        ]
        report = svc.analyze_districts(readings)
        self.assertEqual(report.total_samples, 2)
        self.assertAlmostEqual(report.global_raw_mean, 3.2, places=6)

    def test_empty_input_and_district_residual_calculation(self) -> None:
        svc = DistrictBiasAdjusterService()
        empty_report = svc.analyze_districts([])
        self.assertEqual(empty_report.total_samples, 0)
        self.assertEqual(empty_report.strata, {})

        readings = [_obs(f"r-{i}", "d-1", 3.0, 0.9) for i in range(8)]
        report = svc.analyze_districts(readings)
        probe = _obs("p-1", "d-1", 3.7, 0.9)
        residual = svc.compute_district_residual(probe, report)
        self.assertAlmostEqual(residual, 0.7, places=6)

    def test_invalid_configuration_rejected(self) -> None:
        with self.assertRaises(BiasAdjustmentError):
            DistrictBiasAdjusterService(min_propensity=0.0)
        with self.assertRaises(BiasAdjustmentError):
            DistrictBiasAdjusterService(max_weight_ratio=0.5)
        with self.assertRaises(BiasAdjustmentError):
            DistrictBiasAdjusterService(prior_pseudo_count=0.0)


if __name__ == "__main__":
    unittest.main()
