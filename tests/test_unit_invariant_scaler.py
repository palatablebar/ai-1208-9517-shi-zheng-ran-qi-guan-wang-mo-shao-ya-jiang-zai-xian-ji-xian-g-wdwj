from __future__ import annotations

import math
import unittest

from gas_grid_pressure.grid_baseline_sqlite import PolicyParams, SegmentPolicyRecord
from gas_grid_pressure.meter_telemetry_intake import (
    MeterObservationState,
    MeterTelemetryIntakeService,
    NormalizedMeterReading,
    RawMeterFrame,
)
from gas_grid_pressure.unit_invariant_scaler import (
    ScalerError,
    UnitInvariantScalerService,
)


def _policy(segment_id: str = "SEG-S1", version: int = 1, epoch: str = "ep-1", nominal: float = 3.2) -> SegmentPolicyRecord:
    return SegmentPolicyRecord(
        segment_id=segment_id,
        active_version=version,
        epoch_token=epoch,
        params=PolicyParams(nominal_pressure_kpa=nominal, pressure_span_kpa=0.4),
        updated_at_ms=1000,
        change_note="test",
    )


def _reading(rid: str, seg: str, drop: float, ts: int, flow: float = 100.0) -> NormalizedMeterReading:
    return NormalizedMeterReading(
        reading_id=rid,
        segment_id=seg,
        meter_id="M-1",
        district_id="D-1",
        event_time_ms=ts,
        arrival_time_ms=ts,
        inlet_kpa=25.0 + drop,
        outlet_kpa=25.0,
        pressure_drop_kpa=drop,
        flow_m3h=flow,
        meter_state=MeterObservationState.OBSERVED,
        quality_reason="ok",
        pipe_age_years=12,
        reporting_propensity=1.0,
        late_arrival_ms=0,
        is_late_arrival=False,
    )


class TestUnitInvariantScaler(unittest.TestCase):
    def test_affine_scale_and_shift_invariance(self) -> None:
        scaler = UnitInvariantScalerService(transient_sigma_cap=4.0)
        pol = _policy()
        baseline = [2.8, 3.0, 3.1, 3.2, 3.25, 3.3, 3.4, 3.55, 3.6, 3.7]
        probes = [3.2, 3.85, 2.5, 9.5]

        orig = scaler.scale_affine_series(pol, baseline, probes)

        scale_factor = 14.503773773
        shift_offset = 1250.75
        transformed_base = [scale_factor * x + shift_offset for x in baseline]
        transformed_probes = [scale_factor * x + shift_offset for x in probes]
        affine = scaler.scale_affine_series(pol, transformed_base, transformed_probes)

        for (z1, clip1), (z2, clip2) in zip(orig, affine):
            self.assertEqual(clip1, clip2)
            self.assertAlmostEqual(z1, z2, places=9)

    def test_unit_converted_intake_streams_produce_identical_scaled_outputs(self) -> None:
        base_drops = [3.0, 3.1, 3.2, 3.3, 3.25, 3.4, 3.5, 3.9]
        intake_a = MeterTelemetryIntakeService()
        intake_b = MeterTelemetryIntakeService()

        frames_kpa = [
            RawMeterFrame(
                reading_id=f"k-{i}",
                segment_id="SEG-U",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=i * 60_000,
                arrival_time_ms=i * 60_000,
                inlet_pressure=25.0 + d,
                outlet_pressure=25.0,
                pressure_unit="kPa",
                flow_value=120.0,
                flow_unit="m3/h",
            )
            for i, d in enumerate(base_drops)
        ]
        frames_psi = [
            RawMeterFrame(
                reading_id=f"p-{i}",
                segment_id="SEG-U",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=i * 60_000,
                arrival_time_ms=i * 60_000,
                inlet_pressure=(25.0 + d) / 6.894757293168,
                outlet_pressure=25.0 / 6.894757293168,
                pressure_unit="psi",
                flow_value=2000.0,
                flow_unit="L/min",
            )
            for i, d in enumerate(base_drops)
        ]

        rep_kpa = intake_a.ingest_batch(frames_kpa)
        rep_psi = intake_b.ingest_batch(frames_psi)
        pol = _policy("SEG-U")
        scaler_a = UnitInvariantScalerService()
        scaler_b = UnitInvariantScalerService()

        out_a = [scaler_a.scale_reading(pol, r) for r in rep_kpa.ordered_readings]
        out_b = [scaler_b.scale_reading(pol, r) for r in rep_psi.ordered_readings]
        for sa, sb in zip(out_a, out_b):
            self.assertAlmostEqual(sa.standardized_drop, sb.standardized_drop, places=9)
            self.assertAlmostEqual(sa.policy_deviation_z, sb.policy_deviation_z, places=9)
            self.assertAlmostEqual(sa.normalized_flow_ratio, sb.normalized_flow_ratio, places=6)

    def test_zero_variance_constant_baseline_safe_handling(self) -> None:
        scaler = UnitInvariantScalerService()
        pol = _policy("SEG-CONST")
        readings = [_reading(f"c-{i}", "SEG-CONST", 3.2, i * 1000) for i in range(8)]
        scaler.fit_readings(pol, readings)

        same = scaler.scale_reading(pol, _reading("c-eq", "SEG-CONST", 3.2, 9000), update_baseline=False)
        self.assertTrue(same.is_constant_baseline)
        self.assertEqual(same.standardized_drop, 0.0)
        self.assertTrue(math.isfinite(same.standardized_drop))

        step = scaler.scale_reading(pol, _reading("c-step", "SEG-CONST", 4.0, 10000), update_baseline=False)
        self.assertTrue(step.is_constant_baseline)
        self.assertGreater(step.standardized_drop, 0.0)
        self.assertTrue(math.isfinite(step.standardized_drop))

    def test_transient_spike_damped_without_corrupting_baseline(self) -> None:
        scaler = UnitInvariantScalerService(transient_sigma_cap=3.5)
        pol = _policy("SEG-SPIKE")
        baseline = [_reading(f"b-{i}", "SEG-SPIKE", 3.0 + 0.05 * (i % 4), i * 1000) for i in range(12)]
        scaler.fit_readings(pol, baseline)
        before_center = scaler.get_state(pol).center

        spike = scaler.scale_reading(pol, _reading("spike", "SEG-SPIKE", 18.0, 13_000), update_baseline=True)
        self.assertTrue(spike.transient_clipped)
        self.assertLess(spike.damped_drop_kpa, 18.0)
        self.assertAlmostEqual(spike.standardized_drop, 3.5, places=6)

        after_center = scaler.get_state(pol).center
        self.assertAlmostEqual(before_center, after_center, delta=0.1)

    def test_policy_version_and_epoch_change_purges_stale_cache(self) -> None:
        scaler = UnitInvariantScalerService()
        pol_v1 = _policy("SEG-VER", version=1, epoch="ep-v1", nominal=3.2)
        winter_readings = [_reading(f"w-{i}", "SEG-VER", 3.2 + 0.03 * i, i * 1000) for i in range(10)]
        scaler.fit_readings(pol_v1, winter_readings)
        st1 = scaler.get_state(pol_v1)
        self.assertEqual(st1.sample_count, 10)
        self.assertEqual(st1.cache_rebuilds, 1)

        pol_v2 = _policy("SEG-VER", version=2, epoch="ep-v2", nominal=2.1)
        st2 = scaler.get_state(pol_v2)
        self.assertEqual(st2.sample_count, 0)
        self.assertEqual(st2.cache_rebuilds, 2)
        self.assertAlmostEqual(st2.center, 2.1, places=6)

    def test_non_observed_and_mismatched_segment_rejected(self) -> None:
        scaler = UnitInvariantScalerService()
        pol = _policy("SEG-A")
        bad_state = NormalizedMeterReading(
            reading_id="m-1",
            segment_id="SEG-A",
            meter_id="M-1",
            district_id="D-1",
            event_time_ms=1000,
            arrival_time_ms=1000,
            inlet_kpa=None,
            outlet_kpa=None,
            pressure_drop_kpa=None,
            flow_m3h=None,
            meter_state=MeterObservationState.MISSING_NOT_MEASURED,
            quality_reason="gap",
            pipe_age_years=10,
            reporting_propensity=1.0,
            late_arrival_ms=0,
            is_late_arrival=False,
        )
        with self.assertRaises(ScalerError):
            scaler.scale_reading(pol, bad_state)
        with self.assertRaises(ScalerError):
            scaler.scale_reading(pol, _reading("other", "SEG-B", 3.1, 1000))


if __name__ == "__main__":
    unittest.main()
