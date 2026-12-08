from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

from gas_grid_pressure.grid_baseline_sqlite.contracts import SegmentPolicyRecord
from gas_grid_pressure.meter_telemetry_intake.contracts import (
    MeterObservationState,
    NormalizedMeterReading,
)
from gas_grid_pressure.pressure_online_stats.contracts import RunningMomentSnapshot
from gas_grid_pressure.unit_invariant_scaler.contracts import (
    ScaledObservation,
    ScalerError,
    SegmentScalerState,
)

_NORMAL_IQR_FACTOR = 1.3489795003921634
_ZERO_SCALE_EPS = 1e-12


def _quantile_sorted(ordered: list[float], q: float) -> float:
    n = len(ordered)
    if n == 0:
        return 0.0
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _shifted_std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    anchor = values[0]
    mean_off = 0.0
    m2 = 0.0
    for idx, val in enumerate(values, 1):
        shifted = val - anchor
        delta = shifted - mean_off
        mean_off += delta / idx
        m2 += delta * (shifted - mean_off)
    return math.sqrt(max(0.0, m2 / n))


@dataclass
class _SegmentCache:
    version_key: tuple[int, str]
    window: deque[float] = field(default_factory=lambda: deque(maxlen=512))
    flow_window: deque[float] = field(default_factory=lambda: deque(maxlen=512))
    transient_clip_count: int = 0
    cache_hits: int = 0
    cache_rebuilds: int = 0


class UnitInvariantScalerService:
    """Version-aware segment normalizer with affine invariance and transient spike damping."""

    def __init__(
        self,
        *,
        min_empirical_samples: int = 4,
        transient_sigma_cap: float = 4.5,
        window_capacity: int = 512,
    ) -> None:
        if min_empirical_samples < 2:
            raise ScalerError("min_empirical_samples must be at least 2")
        if transient_sigma_cap <= 0.0:
            raise ScalerError("transient_sigma_cap must be positive")
        self._min_empirical = min_empirical_samples
        self._transient_cap = transient_sigma_cap
        self._window_capacity = max(16, window_capacity)
        self._caches: dict[str, _SegmentCache] = {}

    def _sync_cache(self, policy: SegmentPolicyRecord) -> _SegmentCache:
        seg = policy.segment_id
        vkey = policy.version_key()
        existing = self._caches.get(seg)
        if existing is None:
            cache = _SegmentCache(
                version_key=vkey,
                window=deque(maxlen=self._window_capacity),
                flow_window=deque(maxlen=self._window_capacity),
                cache_rebuilds=1,
            )
            self._caches[seg] = cache
            return cache
        if existing.version_key != vkey:
            rebuilds = existing.cache_rebuilds + 1
            fresh = _SegmentCache(
                version_key=vkey,
                window=deque(maxlen=self._window_capacity),
                flow_window=deque(maxlen=self._window_capacity),
                cache_rebuilds=rebuilds,
            )
            self._caches[seg] = fresh
            return fresh
        existing.cache_hits += 1
        return existing

    def _estimate_center_and_scale(
        self,
        cache: _SegmentCache,
        policy: SegmentPolicyRecord,
        moment_hint: RunningMomentSnapshot | None = None,
    ) -> tuple[float, float, float, bool]:
        samples = list(cache.window)
        if len(samples) < self._min_empirical:
            if moment_hint is not None and moment_hint.count >= self._min_empirical:
                if moment_hint.is_constant_channel:
                    return (moment_hint.mean, 0.0, 0.0, True)
                return (moment_hint.mean, moment_hint.population_std, moment_hint.population_std, False)
            return (
                policy.params.nominal_pressure_kpa,
                policy.params.pressure_span_kpa,
                policy.params.pressure_span_kpa,
                False,
            )

        ordered = sorted(samples)
        median = _quantile_sorted(ordered, 0.5)
        q25 = _quantile_sorted(ordered, 0.25)
        q75 = _quantile_sorted(ordered, 0.75)
        iqr_scale = (q75 - q25) / _NORMAL_IQR_FACTOR

        trim_k = max(0, int(len(ordered) * 0.1))
        trimmed = ordered[trim_k: len(ordered) - trim_k] if len(ordered) - 2 * trim_k >= 2 else ordered
        trimmed_std = _shifted_std(trimmed)
        full_std = _shifted_std(ordered)

        if ordered[0] == ordered[-1] or max(iqr_scale, trimmed_std, full_std) <= _ZERO_SCALE_EPS * max(1.0, abs(median)):
            return (median, 0.0, 0.0, True)

        if iqr_scale > _ZERO_SCALE_EPS * max(1.0, abs(median)):
            robust_scale = 0.65 * iqr_scale + 0.35 * max(trimmed_std, iqr_scale * 0.5)
        else:
            robust_scale = max(trimmed_std, full_std)

        return (median, robust_scale, iqr_scale, False)

    def fit_readings(
        self,
        policy: SegmentPolicyRecord,
        readings: Iterable[NormalizedMeterReading],
    ) -> SegmentScalerState:
        cache = self._sync_cache(policy)
        for item in readings:
            if item.segment_id != policy.segment_id:
                continue
            if item.meter_state != MeterObservationState.OBSERVED or item.pressure_drop_kpa is None:
                continue
            cache.window.append(item.pressure_drop_kpa)
            if item.flow_m3h is not None and item.flow_m3h >= 0.0:
                cache.flow_window.append(item.flow_m3h)
        return self.get_state(policy)

    def scale_reading(
        self,
        policy: SegmentPolicyRecord,
        reading: NormalizedMeterReading,
        *,
        update_baseline: bool = True,
        moment_hint: RunningMomentSnapshot | None = None,
    ) -> ScaledObservation:
        if reading.meter_state != MeterObservationState.OBSERVED or reading.pressure_drop_kpa is None:
            raise ScalerError(f"Cannot scale non-observed reading {reading.reading_id}")
        if reading.segment_id != policy.segment_id:
            raise ScalerError(
                f"Segment mismatch: reading {reading.segment_id} vs policy {policy.segment_id}"
            )

        cache = self._sync_cache(policy)
        raw_val = reading.pressure_drop_kpa
        center, scale, _iqr, is_const = self._estimate_center_and_scale(cache, policy, moment_hint)

        transient_clipped = False
        damped = raw_val
        if is_const or scale <= 0.0:
            if abs(raw_val - center) <= _ZERO_SCALE_EPS * max(1.0, abs(center)):
                std_z = 0.0
            else:
                delta_policy = (raw_val - center) / policy.params.pressure_span_kpa
                std_z = max(-self._transient_cap, min(self._transient_cap, delta_policy))
                transient_clipped = abs(delta_policy) > self._transient_cap
        else:
            raw_z = (raw_val - center) / scale
            if abs(raw_z) > self._transient_cap:
                transient_clipped = True
                cache.transient_clip_count += 1
                sign = 1.0 if raw_z > 0.0 else -1.0
                damped = center + sign * self._transient_cap * scale
                std_z = sign * self._transient_cap
            else:
                std_z = raw_z

        policy_dev_z = (damped - policy.params.nominal_pressure_kpa) / policy.params.pressure_span_kpa

        if reading.flow_m3h is not None and cache.flow_window:
            ordered_flow = sorted(cache.flow_window)
            flow_med = _quantile_sorted(ordered_flow, 0.5)
            flow_ratio = reading.flow_m3h / flow_med if flow_med > 1e-9 else 1.0
        else:
            flow_ratio = 1.0

        if update_baseline:
            cache.window.append(damped)
            if reading.flow_m3h is not None and reading.flow_m3h >= 0.0:
                cache.flow_window.append(reading.flow_m3h)

        return ScaledObservation(
            reading_id=reading.reading_id,
            segment_id=policy.segment_id,
            policy_version=policy.active_version,
            epoch_token=policy.epoch_token,
            raw_drop_kpa=raw_val,
            damped_drop_kpa=damped,
            standardized_drop=std_z,
            policy_deviation_z=policy_dev_z,
            robust_dispersion=scale,
            transient_clipped=transient_clipped,
            is_constant_baseline=is_const,
            normalized_flow_ratio=flow_ratio,
            reference_center=center,
            reference_scale=scale,
        )

    def scale_affine_series(
        self,
        policy: SegmentPolicyRecord,
        baseline_values: Iterable[float],
        probe_values: Iterable[float],
    ) -> list[tuple[float, bool]]:
        """Fit robust empirical center/scale on baseline_values and return (z_score, clipped) for probe_values."""
        vals = [float(v) for v in baseline_values]
        if not vals:
            raise ScalerError("baseline_values must be non-empty")
        temp_cache = _SegmentCache(version_key=policy.version_key())
        temp_cache.window.extend(vals)
        center, scale, _iqr, is_const = self._estimate_center_and_scale(temp_cache, policy)
        results: list[tuple[float, bool]] = []
        for probe in probe_values:
            if is_const or scale <= 0.0:
                results.append((0.0, False))
                continue
            z = (probe - center) / scale
            if abs(z) > self._transient_cap:
                results.append((math.copysign(self._transient_cap, z), True))
            else:
                results.append((z, False))
        return results

    def get_state(self, policy: SegmentPolicyRecord) -> SegmentScalerState:
        cache = self._sync_cache(policy)
        center, scale, iqr_scale, is_const = self._estimate_center_and_scale(cache, policy)
        return SegmentScalerState(
            segment_id=policy.segment_id,
            policy_version=policy.active_version,
            epoch_token=policy.epoch_token,
            sample_count=len(cache.window),
            center=center,
            scale=scale,
            iqr_scale=iqr_scale,
            is_constant_baseline=is_const,
            transient_clip_count=cache.transient_clip_count,
            cache_hits=cache.cache_hits,
            cache_rebuilds=cache.cache_rebuilds,
        )

    def invalidate_segment(self, segment_id: str) -> None:
        self._caches.pop(segment_id, None)
