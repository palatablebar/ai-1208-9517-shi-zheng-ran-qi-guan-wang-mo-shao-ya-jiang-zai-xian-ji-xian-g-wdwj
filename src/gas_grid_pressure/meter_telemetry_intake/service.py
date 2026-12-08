from __future__ import annotations

import math
from collections import deque
from decimal import Decimal, InvalidOperation
from typing import Iterable

from gas_grid_pressure.meter_telemetry_intake.contracts import (
    FlowUnit,
    IntakeBatchReport,
    MeterObservationState,
    NormalizedMeterReading,
    PressureUnit,
    RawMeterFrame,
    UnsupportedUnitError,
)

PRESSURE_UNIT_FACTORS: dict[PressureUnit, Decimal] = {
    PressureUnit.KPA: Decimal("1"),
    PressureUnit.BAR: Decimal("100"),
    PressureUnit.MBAR: Decimal("0.1"),
    PressureUnit.PSI: Decimal("6.894757293168"),
    PressureUnit.PA: Decimal("0.001"),
    PressureUnit.MMH2O: Decimal("0.00980665"),
}

FLOW_UNIT_FACTORS: dict[FlowUnit, Decimal] = {
    FlowUnit.M3_H: Decimal("1"),
    FlowUnit.NM3_H: Decimal("1"),
    FlowUnit.L_MIN: Decimal("0.06"),
    FlowUnit.CFH: Decimal("0.028316846592"),
}

_PRESSURE_ALIASES: dict[str, PressureUnit] = {
    "kpa": PressureUnit.KPA,
    "bar": PressureUnit.BAR,
    "mbar": PressureUnit.MBAR,
    "psi": PressureUnit.PSI,
    "pa": PressureUnit.PA,
    "mmh2o": PressureUnit.MMH2O,
}

_FLOW_ALIASES: dict[str, FlowUnit] = {
    "m3/h": FlowUnit.M3_H,
    "nm3/h": FlowUnit.NM3_H,
    "l/min": FlowUnit.L_MIN,
    "cfh": FlowUnit.CFH,
}

DEFAULT_SENTINELS: frozenset[float] = frozenset(
    {-999.0, -999.9, -9999.0, 9999.0, 9999.9, 65535.0, 99999.0}
)


def parse_pressure_unit(label: str) -> PressureUnit:
    key = label.strip().lower()
    if key not in _PRESSURE_ALIASES:
        raise UnsupportedUnitError(f"Unsupported pressure unit: {label!r}")
    return _PRESSURE_ALIASES[key]


def parse_flow_unit(label: str) -> FlowUnit:
    key = label.strip().lower()
    if key not in _FLOW_ALIASES:
        raise UnsupportedUnitError(f"Unsupported flow unit: {label!r}")
    return _FLOW_ALIASES[key]


def _parse_decimal_opt(raw: float | str | None) -> tuple[Decimal | None, bool]:
    """Return (Decimal | None, is_invalid_numeric). Blank/None is missing; NaN/Inf/bad token is sentinel."""
    if raw is None:
        return (None, False)
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.lower() in {"null", "none", "na", "n/a", "-"}:
            return (None, False)
        if text.lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity"}:
            return (None, True)
        try:
            dec = Decimal(text)
        except InvalidOperation:
            return (None, True)
        return (dec, not dec.is_finite())
    val = float(raw)
    if not math.isfinite(val):
        return (None, True)
    return (Decimal(str(val)), False)


def convert_pressure_to_kpa(value: float | Decimal, unit: str | PressureUnit) -> float:
    parsed_unit = unit if isinstance(unit, PressureUnit) else parse_pressure_unit(unit)
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return float(dec * PRESSURE_UNIT_FACTORS[parsed_unit])


def convert_flow_to_m3h(value: float | Decimal, unit: str | FlowUnit) -> float:
    parsed_unit = unit if isinstance(unit, FlowUnit) else parse_flow_unit(unit)
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return float(dec * FLOW_UNIT_FACTORS[parsed_unit])


class MeterTelemetryIntakeService:
    """Ingests out-of-order heterogeneous gas telemetry, normalizes units, and classifies sensor states."""

    def __init__(
        self,
        *,
        min_physical_pressure_kpa: float = -5.0,
        max_physical_pressure_kpa: float = 1600.0,
        stuck_flatline_run: int = 5,
        late_threshold_ms: int = 120_000,
        sentinel_values: Iterable[float] = DEFAULT_SENTINELS,
    ) -> None:
        self._min_kpa = min_physical_pressure_kpa
        self._max_kpa = max_physical_pressure_kpa
        self._stuck_run = max(2, stuck_flatline_run)
        self._late_threshold_ms = max(0, late_threshold_ms)
        self._sentinels = frozenset(float(x) for x in sentinel_values)
        self._seen_reading_ids: set[str] = set()
        self._segment_watermarks: dict[str, int] = {}
        self._meter_recent: dict[str, deque[tuple[int, float, float | None]]] = {}

    def _is_raw_sentinel(self, dec: Decimal) -> bool:
        val = float(dec)
        if not math.isfinite(val):
            return True
        return any(abs(val - s) <= 1e-6 for s in self._sentinels)

    def _check_flatline(self, meter_id: str, event_time_ms: int, drop_kpa: float, flow_m3h: float | None) -> bool:
        history = self._meter_recent.setdefault(meter_id, deque(maxlen=self._stuck_run))
        if history and event_time_ms <= history[-1][0]:
            return False
        history.append((event_time_ms, round(drop_kpa, 9), None if flow_m3h is None else round(flow_m3h, 6)))
        if len(history) < self._stuck_run:
            return False
        drops = {entry[1] for entry in history}
        if len(drops) != 1:
            return False
        flows = [entry[2] for entry in history if entry[2] is not None]
        if len(flows) >= 2 and (max(flows) - min(flows)) > 0.25:
            return True
        return False

    def ingest_batch(self, frames: Iterable[RawMeterFrame]) -> IntakeBatchReport:
        deduped: list[RawMeterFrame] = []
        duplicate_count = 0
        for frame in frames:
            if frame.reading_id in self._seen_reading_ids:
                duplicate_count += 1
                continue
            self._seen_reading_ids.add(frame.reading_id)
            deduped.append(frame)

        deduped.sort(key=lambda item: (item.event_time_ms, item.arrival_time_ms, item.reading_id))

        normalized: list[NormalizedMeterReading] = []
        accepted = 0
        missing = 0
        sentinel = 0
        late_count = 0
        max_watermark = 0

        for frame in deduped:
            p_unit = parse_pressure_unit(frame.pressure_unit)
            f_unit = parse_flow_unit(frame.flow_unit)
            prev_wm = self._segment_watermarks.get(frame.segment_id, 0)
            arrival_delay = max(0, frame.arrival_time_ms - frame.event_time_ms)
            is_late = arrival_delay > self._late_threshold_ms or (prev_wm > 0 and frame.event_time_ms < prev_wm)
            if is_late:
                late_count += 1
            new_wm = max(prev_wm, frame.event_time_ms)
            self._segment_watermarks[frame.segment_id] = new_wm
            max_watermark = max(max_watermark, new_wm)

            flow_dec, flow_bad = _parse_decimal_opt(frame.flow_value)
            flow_m3h: float | None = None
            flow_sentinel = False
            if flow_bad:
                flow_sentinel = True
            elif flow_dec is not None:
                if self._is_raw_sentinel(flow_dec) or float(flow_dec) < 0.0:
                    flow_sentinel = True
                else:
                    flow_m3h = float(flow_dec * FLOW_UNIT_FACTORS[f_unit])

            if frame.maintenance_flag:
                missing += 1
                normalized.append(
                    NormalizedMeterReading(
                        reading_id=frame.reading_id,
                        segment_id=frame.segment_id,
                        meter_id=frame.meter_id,
                        district_id=frame.district_id,
                        event_time_ms=frame.event_time_ms,
                        arrival_time_ms=frame.arrival_time_ms,
                        inlet_kpa=None,
                        outlet_kpa=None,
                        pressure_drop_kpa=None,
                        flow_m3h=flow_m3h,
                        meter_state=MeterObservationState.MISSING_NOT_MEASURED,
                        quality_reason="scheduled_maintenance_gap",
                        pipe_age_years=max(0, frame.pipe_age_years),
                        reporting_propensity=max(0.01, min(1.0, frame.reporting_propensity)),
                        late_arrival_ms=arrival_delay,
                        is_late_arrival=is_late,
                    )
                )
                continue

            inlet_dec, inlet_bad = _parse_decimal_opt(frame.inlet_pressure)
            outlet_dec, outlet_bad = _parse_decimal_opt(frame.outlet_pressure)
            direct_dec, direct_bad = _parse_decimal_opt(frame.pressure_drop_direct)

            if flow_sentinel or inlet_bad or outlet_bad or direct_bad:
                sentinel += 1
                normalized.append(
                    self._make_fault_reading(frame, flow_m3h, arrival_delay, is_late, "invalid_numeric_or_flow_sentinel")
                )
                continue

            if direct_dec is None and (inlet_dec is None or outlet_dec is None):
                missing += 1
                normalized.append(
                    NormalizedMeterReading(
                        reading_id=frame.reading_id,
                        segment_id=frame.segment_id,
                        meter_id=frame.meter_id,
                        district_id=frame.district_id,
                        event_time_ms=frame.event_time_ms,
                        arrival_time_ms=frame.arrival_time_ms,
                        inlet_kpa=None if inlet_dec is None else convert_pressure_to_kpa(inlet_dec, p_unit),
                        outlet_kpa=None if outlet_dec is None else convert_pressure_to_kpa(outlet_dec, p_unit),
                        pressure_drop_kpa=None,
                        flow_m3h=flow_m3h,
                        meter_state=MeterObservationState.MISSING_NOT_MEASURED,
                        quality_reason="unmeasured_pressure_channel",
                        pipe_age_years=max(0, frame.pipe_age_years),
                        reporting_propensity=max(0.01, min(1.0, frame.reporting_propensity)),
                        late_arrival_ms=arrival_delay,
                        is_late_arrival=is_late,
                    )
                )
                continue

            factor = PRESSURE_UNIT_FACTORS[p_unit]
            raw_checks = [d for d in (inlet_dec, outlet_dec, direct_dec) if d is not None]
            if any(self._is_raw_sentinel(d) for d in raw_checks):
                sentinel += 1
                normalized.append(
                    self._make_fault_reading(frame, flow_m3h, arrival_delay, is_late, "sentinel_code_detected")
                )
                continue

            inlet_kpa = None if inlet_dec is None else float(inlet_dec * factor)
            outlet_kpa = None if outlet_dec is None else float(outlet_dec * factor)
            if direct_dec is not None:
                drop_kpa = float(direct_dec * factor)
            else:
                assert inlet_dec is not None and outlet_dec is not None
                drop_kpa = float((inlet_dec - outlet_dec) * factor)

            bounds_failed = False
            for val in (inlet_kpa, outlet_kpa):
                if val is not None and (val < self._min_kpa or val > self._max_kpa):
                    bounds_failed = True
            if drop_kpa < self._min_kpa or drop_kpa > self._max_kpa:
                bounds_failed = True

            if bounds_failed:
                sentinel += 1
                normalized.append(
                    self._make_fault_reading(frame, flow_m3h, arrival_delay, is_late, "physical_range_exceeded")
                )
                continue

            if self._check_flatline(frame.meter_id, frame.event_time_ms, drop_kpa, flow_m3h):
                sentinel += 1
                normalized.append(
                    NormalizedMeterReading(
                        reading_id=frame.reading_id,
                        segment_id=frame.segment_id,
                        meter_id=frame.meter_id,
                        district_id=frame.district_id,
                        event_time_ms=frame.event_time_ms,
                        arrival_time_ms=frame.arrival_time_ms,
                        inlet_kpa=inlet_kpa,
                        outlet_kpa=outlet_kpa,
                        pressure_drop_kpa=None,
                        flow_m3h=flow_m3h,
                        meter_state=MeterObservationState.SENSOR_STUCK_SENTINEL,
                        quality_reason="frozen_pressure_sensor_flatline",
                        pipe_age_years=max(0, frame.pipe_age_years),
                        reporting_propensity=max(0.01, min(1.0, frame.reporting_propensity)),
                        late_arrival_ms=arrival_delay,
                        is_late_arrival=is_late,
                    )
                )
                continue

            accepted += 1
            normalized.append(
                NormalizedMeterReading(
                    reading_id=frame.reading_id,
                    segment_id=frame.segment_id,
                    meter_id=frame.meter_id,
                    district_id=frame.district_id,
                    event_time_ms=frame.event_time_ms,
                    arrival_time_ms=frame.arrival_time_ms,
                    inlet_kpa=inlet_kpa,
                    outlet_kpa=outlet_kpa,
                    pressure_drop_kpa=drop_kpa,
                    flow_m3h=flow_m3h,
                    meter_state=MeterObservationState.OBSERVED,
                    quality_reason="ok",
                    pipe_age_years=max(0, frame.pipe_age_years),
                    reporting_propensity=max(0.01, min(1.0, frame.reporting_propensity)),
                    late_arrival_ms=arrival_delay,
                    is_late_arrival=is_late,
                )
            )

        return IntakeBatchReport(
            ordered_readings=tuple(normalized),
            accepted_count=accepted,
            missing_count=missing,
            sentinel_count=sentinel,
            duplicate_count=duplicate_count,
            late_count=late_count,
            watermark_event_ms=max_watermark,
        )

    @staticmethod
    def _make_fault_reading(
        frame: RawMeterFrame,
        flow_m3h: float | None,
        arrival_delay: int,
        is_late: bool,
        reason: str,
    ) -> NormalizedMeterReading:
        return NormalizedMeterReading(
            reading_id=frame.reading_id,
            segment_id=frame.segment_id,
            meter_id=frame.meter_id,
            district_id=frame.district_id,
            event_time_ms=frame.event_time_ms,
            arrival_time_ms=frame.arrival_time_ms,
            inlet_kpa=None,
            outlet_kpa=None,
            pressure_drop_kpa=None,
            flow_m3h=flow_m3h,
            meter_state=MeterObservationState.SENSOR_STUCK_SENTINEL,
            quality_reason=reason,
            pipe_age_years=max(0, frame.pipe_age_years),
            reporting_propensity=max(0.01, min(1.0, frame.reporting_propensity)),
            late_arrival_ms=arrival_delay,
            is_late_arrival=is_late,
        )

    @staticmethod
    def filter_causal_as_of(
        readings: Iterable[NormalizedMeterReading],
        cutoff_event_ms: int,
        cutoff_arrival_ms: int | None = None,
    ) -> list[NormalizedMeterReading]:
        """Return only readings causally observable at the specified point in time."""
        arrival_cap = cutoff_event_ms if cutoff_arrival_ms is None else cutoff_arrival_ms
        selected = [
            item
            for item in readings
            if item.event_time_ms <= cutoff_event_ms and item.arrival_time_ms <= arrival_cap
        ]
        selected.sort(key=lambda item: (item.event_time_ms, item.arrival_time_ms, item.reading_id))
        return selected

    def reset_meter_tracking(self) -> None:
        self._seen_reading_ids.clear()
        self._segment_watermarks.clear()
        self._meter_recent.clear()
