from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class TelemetryIntakeError(Exception):
    """Base error raised while validating or normalizing meter telemetry."""


class UnsupportedUnitError(TelemetryIntakeError):
    """Raised when an unknown pressure or flow unit label is supplied."""


class MeterObservationState(str, Enum):
    OBSERVED = "observed"
    MISSING_NOT_MEASURED = "missing_not_measured"
    SENSOR_STUCK_SENTINEL = "sensor_stuck_sentinel"


class PressureUnit(str, Enum):
    KPA = "kPa"
    BAR = "bar"
    MBAR = "mbar"
    PSI = "psi"
    PA = "Pa"
    MMH2O = "mmH2O"


class FlowUnit(str, Enum):
    M3_H = "m3/h"
    NM3_H = "Nm3/h"
    L_MIN = "L/min"
    CFH = "cfh"


@dataclass(frozen=True)
class RawMeterFrame:
    reading_id: str
    segment_id: str
    meter_id: str
    district_id: str
    event_time_ms: int
    arrival_time_ms: int
    inlet_pressure: float | str | None = None
    outlet_pressure: float | str | None = None
    pressure_unit: str = "kPa"
    flow_value: float | str | None = None
    flow_unit: str = "m3/h"
    pipe_age_years: int = 15
    reporting_propensity: float = 1.0
    pressure_drop_direct: float | str | None = None
    maintenance_flag: bool = False

    def __post_init__(self) -> None:
        if not self.reading_id.strip():
            raise TelemetryIntakeError("reading_id cannot be empty")
        if not self.segment_id.strip() or not self.meter_id.strip():
            raise TelemetryIntakeError("segment_id and meter_id must be provided")
        if self.event_time_ms < 0 or self.arrival_time_ms < 0:
            raise TelemetryIntakeError("timestamps must be non-negative epoch milliseconds")


@dataclass(frozen=True)
class NormalizedMeterReading:
    reading_id: str
    segment_id: str
    meter_id: str
    district_id: str
    event_time_ms: int
    arrival_time_ms: int
    inlet_kpa: float | None
    outlet_kpa: float | None
    pressure_drop_kpa: float | None
    flow_m3h: float | None
    meter_state: MeterObservationState
    quality_reason: str
    pipe_age_years: int
    reporting_propensity: float
    late_arrival_ms: int
    is_late_arrival: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["meter_state"] = self.meter_state.value
        return payload


@dataclass(frozen=True)
class IntakeBatchReport:
    ordered_readings: tuple[NormalizedMeterReading, ...]
    accepted_count: int
    missing_count: int
    sentinel_count: int
    duplicate_count: int
    late_count: int
    watermark_event_ms: int
