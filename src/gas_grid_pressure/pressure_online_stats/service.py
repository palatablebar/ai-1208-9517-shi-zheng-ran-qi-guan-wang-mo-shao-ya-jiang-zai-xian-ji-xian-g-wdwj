from __future__ import annotations

import math
from typing import Iterable

from gas_grid_pressure.meter_telemetry_intake.contracts import (
    MeterObservationState,
    NormalizedMeterReading,
)
from gas_grid_pressure.pressure_online_stats.contracts import (
    OnlineStatsError,
    PartitionStatsState,
    RunningMomentSnapshot,
)

_ZERO_VARIANCE_EPS = 1e-18


def merge_partition_states(left: PartitionStatsState, right: PartitionStatsState) -> PartitionStatsState:
    """Associatively combine two shifted statistical partitions without precision collapse."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    total_n = left.count + right.count
    delta = (right.anchor - left.anchor) + (right.mean_offset - left.mean_offset)
    combined_offset = left.mean_offset + delta * (right.count / total_n)
    combined_m2 = left.m2 + right.m2 + (delta * delta) * (left.count * right.count / total_n)

    min_val = left.min_value if right.min_value is None else (
        right.min_value if left.min_value is None else min(left.min_value, right.min_value)
    )
    max_val = left.max_value if right.max_value is None else (
        right.max_value if left.max_value is None else max(left.max_value, right.max_value)
    )

    if left.pair_count == 0:
        p_cnt = right.pair_count
        p_anc, p_off = right.pair_p_anchor, right.pair_p_offset
        f_anc, f_off, f_m2 = right.pair_f_anchor, right.pair_f_offset, right.pair_f_m2
        co_m = right.pair_co_moment
    elif right.pair_count == 0:
        p_cnt = left.pair_count
        p_anc, p_off = left.pair_p_anchor, left.pair_p_offset
        f_anc, f_off, f_m2 = left.pair_f_anchor, left.pair_f_offset, left.pair_f_m2
        co_m = left.pair_co_moment
    else:
        p_cnt = left.pair_count + right.pair_count
        dp = (right.pair_p_anchor - left.pair_p_anchor) + (right.pair_p_offset - left.pair_p_offset)
        df = (right.pair_f_anchor - left.pair_f_anchor) + (right.pair_f_offset - left.pair_f_offset)
        p_anc = left.pair_p_anchor
        p_off = left.pair_p_offset + dp * (right.pair_count / p_cnt)
        f_anc = left.pair_f_anchor
        f_off = left.pair_f_offset + df * (right.pair_count / p_cnt)
        weight = left.pair_count * right.pair_count / p_cnt
        f_m2 = left.pair_f_m2 + right.pair_f_m2 + (df * df) * weight
        co_m = left.pair_co_moment + right.pair_co_moment + (dp * df) * weight

    return PartitionStatsState(
        count=total_n,
        anchor=left.anchor,
        mean_offset=combined_offset,
        m2=max(0.0, combined_m2),
        min_value=min_val,
        max_value=max_val,
        pair_count=p_cnt,
        pair_p_anchor=p_anc,
        pair_p_offset=p_off,
        pair_f_anchor=f_anc,
        pair_f_offset=f_off,
        pair_f_m2=max(0.0, f_m2),
        pair_co_moment=co_m,
    )


class SegmentStatsAccumulator:
    """Single-pass streaming accumulator for one gas pipeline segment."""

    def __init__(self, segment_id: str, half_life_ms: int = 21_600_000) -> None:
        if half_life_ms <= 0:
            raise OnlineStatsError("half_life_ms must be positive")
        self._segment_id = segment_id
        self._half_life_ms = half_life_ms
        self._state = PartitionStatsState()
        self._ewma_initialized = False
        self._ewma_mean = 0.0
        self._ewma_var = 0.0
        self._last_event_ms = 0

    def update_scalar(
        self,
        pressure_drop: float,
        flow_m3h: float | None = None,
        event_time_ms: int = 0,
    ) -> None:
        if not math.isfinite(pressure_drop):
            raise OnlineStatsError("pressure_drop must be finite")
        if flow_m3h is not None and not math.isfinite(flow_m3h):
            raise OnlineStatsError("flow_m3h must be finite when present")

        st = self._state
        if st.count == 0:
            new_count = 1
            anchor = pressure_drop
            mean_off = 0.0
            m2 = 0.0
            min_v = pressure_drop
            max_v = pressure_drop
        else:
            new_count = st.count + 1
            anchor = st.anchor
            shifted = pressure_drop - anchor
            delta = shifted - st.mean_offset
            mean_off = st.mean_offset + delta / new_count
            delta2 = shifted - mean_off
            m2 = max(0.0, st.m2 + delta * delta2)
            min_v = pressure_drop if st.min_value is None else min(st.min_value, pressure_drop)
            max_v = pressure_drop if st.max_value is None else max(st.max_value, pressure_drop)

        p_cnt = st.pair_count
        p_anc, p_off = st.pair_p_anchor, st.pair_p_offset
        f_anc, f_off, f_m2 = st.pair_f_anchor, st.pair_f_offset, st.pair_f_m2
        co_m = st.pair_co_moment

        if flow_m3h is not None:
            if p_cnt == 0:
                p_cnt = 1
                p_anc = pressure_drop
                p_off = 0.0
                f_anc = flow_m3h
                f_off = 0.0
                f_m2 = 0.0
                co_m = 0.0
            else:
                p_cnt += 1
                sp = pressure_drop - p_anc
                sf = flow_m3h - f_anc
                dp = sp - p_off
                df = sf - f_off
                p_off += dp / p_cnt
                f_off += df / p_cnt
                df2 = sf - f_off
                f_m2 = max(0.0, f_m2 + df * df2)
                co_m += dp * df2

        self._state = PartitionStatsState(
            count=new_count,
            anchor=anchor,
            mean_offset=mean_off,
            m2=m2,
            min_value=min_v,
            max_value=max_v,
            pair_count=p_cnt,
            pair_p_anchor=p_anc,
            pair_p_offset=p_off,
            pair_f_anchor=f_anc,
            pair_f_offset=f_off,
            pair_f_m2=f_m2,
            pair_co_moment=co_m,
        )
        self._update_ewma(pressure_drop, event_time_ms)

    def _update_ewma(self, value: float, event_time_ms: int) -> None:
        if not self._ewma_initialized:
            self._ewma_initialized = True
            self._ewma_mean = value
            self._ewma_var = 0.0
            self._last_event_ms = event_time_ms
            return
        dt = max(0, event_time_ms - self._last_event_ms)
        if dt == 0:
            alpha = 0.12
        else:
            decay = math.exp(-math.log(2.0) * (dt / self._half_life_ms))
            alpha = max(0.02, min(0.85, 1.0 - decay))
        diff = value - self._ewma_mean
        incr = alpha * diff
        self._ewma_mean += incr
        self._ewma_var = max(0.0, (1.0 - alpha) * (self._ewma_var + diff * incr))
        self._last_event_ms = max(self._last_event_ms, event_time_ms)

    def merge_state(self, other_state: PartitionStatsState) -> None:
        self._state = merge_partition_states(self._state, other_state)

    def export_state(self) -> PartitionStatsState:
        return self._state

    def is_constant_channel(self) -> bool:
        st = self._state
        if st.count == 0:
            return True
        if st.count == 1:
            return True
        if st.min_value is not None and st.max_value is not None and st.min_value == st.max_value:
            return True
        scale_floor = _ZERO_VARIANCE_EPS * max(1.0, abs(st.mean))
        return st.population_variance <= scale_floor

    def safe_z_score(self, value: float) -> float:
        if self._state.count == 0 or self.is_constant_channel():
            return 0.0
        std = math.sqrt(self._state.population_variance)
        if std <= 0.0 or not math.isfinite(std):
            return 0.0
        return (value - self._state.mean) / std

    def snapshot(self) -> RunningMomentSnapshot:
        st = self._state
        const = self.is_constant_channel()
        pop_var = 0.0 if const else st.population_variance
        smp_var = 0.0 if const else st.sample_variance
        return RunningMomentSnapshot(
            segment_id=self._segment_id,
            count=st.count,
            mean=st.mean,
            population_variance=pop_var,
            sample_variance=smp_var,
            population_std=math.sqrt(pop_var),
            sample_std=math.sqrt(smp_var),
            min_value=st.min_value,
            max_value=st.max_value,
            is_constant_channel=const,
            covariance_pressure_flow=st.covariance_pressure_flow,
            flow_mean=st.flow_mean,
            flow_variance=st.flow_variance,
            ewma_mean=self._ewma_mean if self._ewma_initialized else st.mean,
            ewma_std=math.sqrt(max(0.0, self._ewma_var)),
            last_event_time_ms=self._last_event_ms,
        )


class PressureOnlineStatsService:
    """Manages online pressure-drop baseline accumulators across gas grid segments."""

    def __init__(self, half_life_ms: int = 21_600_000) -> None:
        self._half_life_ms = half_life_ms
        self._accumulators: dict[str, SegmentStatsAccumulator] = {}

    def _get_or_create(self, segment_id: str) -> SegmentStatsAccumulator:
        acc = self._accumulators.get(segment_id)
        if acc is None:
            acc = SegmentStatsAccumulator(segment_id, half_life_ms=self._half_life_ms)
            self._accumulators[segment_id] = acc
        return acc

    def ingest_readings(self, readings: Iterable[NormalizedMeterReading]) -> dict[str, RunningMomentSnapshot]:
        touched: set[str] = set()
        for item in readings:
            if item.meter_state != MeterObservationState.OBSERVED or item.pressure_drop_kpa is None:
                continue
            acc = self._get_or_create(item.segment_id)
            acc.update_scalar(item.pressure_drop_kpa, item.flow_m3h, item.event_time_ms)
            touched.add(item.segment_id)
        return {seg: self._accumulators[seg].snapshot() for seg in sorted(touched)}

    def ingest_values(
        self,
        segment_id: str,
        values: Iterable[float],
        flows: Iterable[float | None] | None = None,
    ) -> RunningMomentSnapshot:
        acc = self._get_or_create(segment_id)
        if flows is None:
            for idx, val in enumerate(values):
                acc.update_scalar(val, None, idx * 60_000)
        else:
            for idx, (val, flow) in enumerate(zip(values, flows)):
                acc.update_scalar(val, flow, idx * 60_000)
        return acc.snapshot()

    def build_partition(
        self,
        values: Iterable[float],
        flows: Iterable[float | None] | None = None,
    ) -> PartitionStatsState:
        temp = SegmentStatsAccumulator("_partition", half_life_ms=self._half_life_ms)
        if flows is None:
            for val in values:
                temp.update_scalar(val, None, 0)
        else:
            for val, flow in zip(values, flows):
                temp.update_scalar(val, flow, 0)
        return temp.export_state()

    def merge_partitions_into_segment(
        self,
        segment_id: str,
        partitions: Iterable[PartitionStatsState],
    ) -> RunningMomentSnapshot:
        merged = PartitionStatsState()
        for part in partitions:
            merged = merge_partition_states(merged, part)
        acc = SegmentStatsAccumulator(segment_id, half_life_ms=self._half_life_ms)
        acc.merge_state(merged)
        self._accumulators[segment_id] = acc
        return acc.snapshot()

    def rebuild_segment(
        self,
        segment_id: str,
        readings: Iterable[NormalizedMeterReading],
    ) -> RunningMomentSnapshot:
        acc = SegmentStatsAccumulator(segment_id, half_life_ms=self._half_life_ms)
        ordered = sorted(
            (r for r in readings if r.meter_state == MeterObservationState.OBSERVED and r.pressure_drop_kpa is not None),
            key=lambda r: (r.event_time_ms, r.arrival_time_ms, r.reading_id),
        )
        for item in ordered:
            assert item.pressure_drop_kpa is not None
            acc.update_scalar(item.pressure_drop_kpa, item.flow_m3h, item.event_time_ms)
        self._accumulators[segment_id] = acc
        return acc.snapshot()

    def get_snapshot(self, segment_id: str) -> RunningMomentSnapshot:
        return self._get_or_create(segment_id).snapshot()

    def safe_z_score(self, segment_id: str, value: float) -> float:
        return self._get_or_create(segment_id).safe_z_score(value)

    def reset_segment(self, segment_id: str) -> None:
        self._accumulators.pop(segment_id, None)
