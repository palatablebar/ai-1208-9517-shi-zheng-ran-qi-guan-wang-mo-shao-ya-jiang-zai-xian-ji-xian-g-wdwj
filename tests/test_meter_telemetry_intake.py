from __future__ import annotations

import unittest

from gas_grid_pressure.meter_telemetry_intake import (
    MeterObservationState,
    MeterTelemetryIntakeService,
    RawMeterFrame,
    UnsupportedUnitError,
    convert_flow_to_m3h,
    convert_pressure_to_kpa,
)


class TestMeterTelemetryIntake(unittest.TestCase):
    def test_heterogeneous_pressure_and_flow_unit_equivalence(self) -> None:
        svc = MeterTelemetryIntakeService()
        base_drop = 3.45
        inlet_kpa = 28.45
        outlet_kpa = 25.00
        frames = [
            RawMeterFrame(
                reading_id="u-kpa",
                segment_id="SEG-01",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=1000,
                arrival_time_ms=1010,
                inlet_pressure=inlet_kpa,
                outlet_pressure=outlet_kpa,
                pressure_unit="kPa",
                flow_value=120.0,
                flow_unit="m3/h",
            ),
            RawMeterFrame(
                reading_id="u-bar",
                segment_id="SEG-01",
                meter_id="M-2",
                district_id="D-1",
                event_time_ms=2000,
                arrival_time_ms=2010,
                inlet_pressure=inlet_kpa / 100.0,
                outlet_pressure=outlet_kpa / 100.0,
                pressure_unit="bar",
                flow_value=2000.0,
                flow_unit="L/min",
            ),
            RawMeterFrame(
                reading_id="u-psi",
                segment_id="SEG-01",
                meter_id="M-3",
                district_id="D-1",
                event_time_ms=3000,
                arrival_time_ms=3010,
                inlet_pressure=inlet_kpa / 6.894757293168,
                outlet_pressure=outlet_kpa / 6.894757293168,
                pressure_unit="psi",
                flow_value=120.0 / 0.028316846592,
                flow_unit="cfh",
            ),
            RawMeterFrame(
                reading_id="u-mbar",
                segment_id="SEG-01",
                meter_id="M-4",
                district_id="D-1",
                event_time_ms=4000,
                arrival_time_ms=4010,
                inlet_pressure=inlet_kpa * 10.0,
                outlet_pressure=outlet_kpa * 10.0,
                pressure_unit="mbar",
                flow_value=120.0,
                flow_unit="Nm3/h",
            ),
        ]
        report = svc.ingest_batch(frames)
        self.assertEqual(report.accepted_count, 4)
        for reading in report.ordered_readings:
            self.assertEqual(reading.meter_state, MeterObservationState.OBSERVED)
            self.assertIsNotNone(reading.pressure_drop_kpa)
            self.assertIsNotNone(reading.flow_m3h)
            self.assertAlmostEqual(reading.pressure_drop_kpa or 0.0, base_drop, places=9)
            self.assertAlmostEqual(reading.flow_m3h or 0.0, 120.0, places=6)

    def test_three_state_missing_vs_sentinel_classification(self) -> None:
        svc = MeterTelemetryIntakeService()
        frames = [
            RawMeterFrame(
                reading_id="ok-1",
                segment_id="SEG-02",
                meter_id="M-1",
                district_id="D-2",
                event_time_ms=1000,
                arrival_time_ms=1100,
                inlet_pressure=28.2,
                outlet_pressure=25.0,
                flow_value=95.0,
            ),
            RawMeterFrame(
                reading_id="miss-none",
                segment_id="SEG-02",
                meter_id="M-1",
                district_id="D-2",
                event_time_ms=2000,
                arrival_time_ms=2100,
                inlet_pressure=None,
                outlet_pressure=25.0,
                flow_value=94.0,
            ),
            RawMeterFrame(
                reading_id="miss-maint",
                segment_id="SEG-02",
                meter_id="M-1",
                district_id="D-2",
                event_time_ms=3000,
                arrival_time_ms=3100,
                inlet_pressure=28.2,
                outlet_pressure=25.0,
                flow_value=94.0,
                maintenance_flag=True,
            ),
            RawMeterFrame(
                reading_id="sent-neg999",
                segment_id="SEG-02",
                meter_id="M-2",
                district_id="D-2",
                event_time_ms=4000,
                arrival_time_ms=4100,
                inlet_pressure=-999.0,
                outlet_pressure=25.0,
                flow_value=90.0,
            ),
            RawMeterFrame(
                reading_id="sent-adc65535",
                segment_id="SEG-02",
                meter_id="M-2",
                district_id="D-2",
                event_time_ms=5000,
                arrival_time_ms=5100,
                inlet_pressure=65535.0,
                outlet_pressure=25.0,
                flow_value=90.0,
            ),
            RawMeterFrame(
                reading_id="sent-nan",
                segment_id="SEG-02",
                meter_id="M-2",
                district_id="D-2",
                event_time_ms=6000,
                arrival_time_ms=6100,
                inlet_pressure="NaN",
                outlet_pressure=25.0,
                flow_value=90.0,
            ),
        ]
        report = svc.ingest_batch(frames)
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.missing_count, 2)
        self.assertEqual(report.sentinel_count, 3)
        by_id = {r.reading_id: r for r in report.ordered_readings}
        self.assertEqual(by_id["ok-1"].meter_state, MeterObservationState.OBSERVED)
        self.assertEqual(by_id["miss-none"].meter_state, MeterObservationState.MISSING_NOT_MEASURED)
        self.assertEqual(by_id["miss-maint"].meter_state, MeterObservationState.MISSING_NOT_MEASURED)
        self.assertEqual(by_id["sent-neg999"].meter_state, MeterObservationState.SENSOR_STUCK_SENTINEL)
        self.assertEqual(by_id["sent-adc65535"].meter_state, MeterObservationState.SENSOR_STUCK_SENTINEL)
        self.assertEqual(by_id["sent-nan"].meter_state, MeterObservationState.SENSOR_STUCK_SENTINEL)

    def test_frozen_sensor_flatline_detection_under_varying_flow(self) -> None:
        svc = MeterTelemetryIntakeService(stuck_flatline_run=4)
        frames = [
            RawMeterFrame(
                reading_id=f"flat-{i}",
                segment_id="SEG-03",
                meter_id="M-STUCK",
                district_id="D-3",
                event_time_ms=10_000 + i * 60_000,
                arrival_time_ms=10_500 + i * 60_000,
                inlet_pressure=28.0,
                outlet_pressure=25.0,
                flow_value=80.0 + i * 12.0,
            )
            for i in range(4)
        ]
        report = svc.ingest_batch(frames)
        self.assertEqual(report.accepted_count, 3)
        self.assertEqual(report.sentinel_count, 1)
        self.assertEqual(report.ordered_readings[-1].meter_state, MeterObservationState.SENSOR_STUCK_SENTINEL)
        self.assertEqual(report.ordered_readings[-1].quality_reason, "frozen_pressure_sensor_flatline")

    def test_out_of_order_sorting_and_causal_point_in_time_filter(self) -> None:
        svc = MeterTelemetryIntakeService(late_threshold_ms=60_000)
        frames = [
            RawMeterFrame(
                reading_id="t3-ontime",
                segment_id="SEG-04",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=300_000,
                arrival_time_ms=301_000,
                pressure_drop_direct=3.3,
            ),
            RawMeterFrame(
                reading_id="t1-late-audit",
                segment_id="SEG-04",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=100_000,
                arrival_time_ms=500_000,
                pressure_drop_direct=4.9,
            ),
            RawMeterFrame(
                reading_id="t2-ontime",
                segment_id="SEG-04",
                meter_id="M-1",
                district_id="D-1",
                event_time_ms=200_000,
                arrival_time_ms=202_000,
                pressure_drop_direct=3.1,
            ),
        ]
        report = svc.ingest_batch(frames)
        self.assertEqual([r.reading_id for r in report.ordered_readings], ["t1-late-audit", "t2-ontime", "t3-ontime"])
        self.assertEqual(report.late_count, 1)

        # At cutoff 350_000, the late audit reading arriving at 500_000 MUST NOT leak into history.
        as_of_350 = svc.filter_causal_as_of(report.ordered_readings, cutoff_event_ms=350_000)
        self.assertEqual([r.reading_id for r in as_of_350], ["t2-ontime", "t3-ontime"])

        # Once arrival cutoff advances to 500_000, the late reading becomes visible.
        as_of_500 = svc.filter_causal_as_of(
            report.ordered_readings, cutoff_event_ms=350_000, cutoff_arrival_ms=500_000
        )
        self.assertEqual([r.reading_id for r in as_of_500], ["t1-late-audit", "t2-ontime", "t3-ontime"])

    def test_duplicate_reading_deduplication(self) -> None:
        svc = MeterTelemetryIntakeService()
        f1 = RawMeterFrame(
            reading_id="dup-001",
            segment_id="SEG-05",
            meter_id="M-1",
            district_id="D-1",
            event_time_ms=1000,
            arrival_time_ms=1005,
            pressure_drop_direct=3.2,
        )
        report = svc.ingest_batch([f1, f1])
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.duplicate_count, 1)

    def test_unsupported_unit_and_direct_conversions(self) -> None:
        self.assertAlmostEqual(convert_pressure_to_kpa(1.0, "bar"), 100.0, places=9)
        self.assertAlmostEqual(convert_flow_to_m3h(100.0, "L/min"), 6.0, places=9)
        with self.assertRaises(UnsupportedUnitError):
            convert_pressure_to_kpa(1.0, "atm_unknown")


if __name__ == "__main__":
    unittest.main()
