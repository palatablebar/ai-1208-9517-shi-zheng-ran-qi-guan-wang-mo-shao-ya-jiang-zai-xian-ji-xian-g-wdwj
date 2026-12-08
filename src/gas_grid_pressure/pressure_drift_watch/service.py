from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

from gas_grid_pressure.grid_baseline_sqlite.contracts import SegmentPolicyRecord
from gas_grid_pressure.pressure_drift_watch.contracts import (
    DiurnalBucket,
    DriftAssessment,
    DriftLevel,
    DriftPoint,
    DriftWatchError,
)
from gas_grid_pressure.unit_invariant_scaler.contracts import ScaledObservation

_CONST_EPS = 1e-12


def classify_diurnal_bucket(event_time_ms: int) -> DiurnalBucket:
    hour = datetime.fromtimestamp(event_time_ms / 1000.0, tz=timezone.utc).hour
    if 6 <= hour <= 21:
        return DiurnalBucket.DAYTIME_PEAK
    return DiurnalBucket.NIGHT_LOW


def _sorted_quantile(ordered: list[float], q: float) -> float:
    n = len(ordered)
    if n == 0:
        return 0.0
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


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
class _SegmentDriftBuffer:
    version_key: tuple[int, str]
    points: dict[str, DriftPoint] = field(default_factory=dict)
    cache_rebuilds: int = 0


class PressureDriftWatchService:
    """Causal event-time sliding-window pressure drift monitor with degenerate-window safeguards."""

    def __init__(
        self,
        *,
        reference_window_size: int = 48,
        active_window_size: int = 24,
        min_samples_per_window: int = 6,
        histogram_bins: int = 6,
        max_buffer_points: int = 1024,
    ) -> None:
        if reference_window_size < 2 or active_window_size < 2:
            raise DriftWatchError("window sizes must be at least 2")
        if min_samples_per_window < 1:
            raise DriftWatchError("min_samples_per_window must be >= 1")
        if histogram_bins < 2:
            raise DriftWatchError("histogram_bins must be >= 2")
        self._ref_size = reference_window_size
        self._act_size = active_window_size
        self._min_samples = min_samples_per_window
        self._hist_bins = histogram_bins
        self._max_buffer = max(max_buffer_points, reference_window_size + active_window_size)
        self._buffers: dict[str, _SegmentDriftBuffer] = {}

    def _sync_buffer(self, policy: SegmentPolicyRecord) -> _SegmentDriftBuffer:
        seg = policy.segment_id
        vkey = policy.version_key()
        buf = self._buffers.get(seg)
        if buf is None:
            fresh = _SegmentDriftBuffer(version_key=vkey, cache_rebuilds=1)
            self._buffers[seg] = fresh
            return fresh
        if buf.version_key != vkey:
            fresh = _SegmentDriftBuffer(version_key=vkey, cache_rebuilds=buf.cache_rebuilds + 1)
            self._buffers[seg] = fresh
            return fresh
        return buf

    def record_observation(
        self,
        policy: SegmentPolicyRecord,
        scaled: ScaledObservation,
        *,
        event_time_ms: int,
        arrival_time_ms: int,
    ) -> None:
        if scaled.segment_id != policy.segment_id:
            raise DriftWatchError(
                f"Segment mismatch: observation {scaled.segment_id} vs policy {policy.segment_id}"
            )
        if (scaled.policy_version, scaled.epoch_token) != policy.version_key():
            raise DriftWatchError(
                f"Stale observation version {(scaled.policy_version, scaled.epoch_token)} "
                f"for active policy {policy.version_key()}"
            )
        if not math.isfinite(scaled.standardized_drop):
            return
        buf = self._sync_buffer(policy)
        bucket = classify_diurnal_bucket(event_time_ms)
        buf.points[scaled.reading_id] = DriftPoint(
            reading_id=scaled.reading_id,
            event_time_ms=event_time_ms,
            arrival_time_ms=arrival_time_ms,
            value=scaled.standardized_drop,
            diurnal_bucket=bucket,
        )
        if len(buf.points) > self._max_buffer:
            ordered = sorted(buf.points.values(), key=lambda p: (p.event_time_ms, p.arrival_time_ms, p.reading_id))
            drop_n = len(ordered) - self._max_buffer
            for item in ordered[:drop_n]:
                buf.points.pop(item.reading_id, None)

    def record_points(
        self,
        policy: SegmentPolicyRecord,
        points: Iterable[DriftPoint],
    ) -> None:
        buf = self._sync_buffer(policy)
        for pt in points:
            if math.isfinite(pt.value):
                buf.points[pt.reading_id] = pt

    def _smoothed_symmetric_divergence(self, ref_vals: list[float], act_vals: list[float]) -> float:
        combined = ref_vals + act_vals
        lo = min(combined)
        hi = max(combined)
        if hi - lo <= _CONST_EPS * max(1.0, abs(lo), abs(hi)):
            return 0.0
        span = hi - lo
        k = self._hist_bins
        ref_counts = [0.0] * k
        act_counts = [0.0] * k
        for v in ref_vals:
            idx = min(k - 1, max(0, int(((v - lo) / span) * k)))
            ref_counts[idx] += 1.0
        for v in act_vals:
            idx = min(k - 1, max(0, int(((v - lo) / span) * k)))
            act_counts[idx] += 1.0

        alpha = 0.5
        ref_den = len(ref_vals) + alpha * k
        act_den = len(act_vals) + alpha * k
        divergence = 0.0
        for r_c, a_c in zip(ref_counts, act_counts):
            p = (r_c + alpha) / ref_den
            q = (a_c + alpha) / act_den
            m = 0.5 * (p + q)
            divergence += 0.5 * (p * math.log(p / m) + q * math.log(q / m))
        return max(0.0, divergence)

    def evaluate_windows(
        self,
        policy: SegmentPolicyRecord,
        reference_values: list[float],
        active_values: list[float],
        *,
        diurnal_bucket: DiurnalBucket = DiurnalBucket.ALL_HOURS,
        cutoff_event_ms: int | None = None,
        cache_rebuilds: int = 1,
    ) -> DriftAssessment:
        ref = [float(v) for v in reference_values if math.isfinite(v)]
        act = [float(v) for v in active_values if math.isfinite(v)]

        if len(ref) < self._min_samples or len(act) < self._min_samples:
            reason = "empty_window" if (not ref or not act) else "below_min_window_samples"
            return DriftAssessment(
                segment_id=policy.segment_id,
                policy_version=policy.active_version,
                epoch_token=policy.epoch_token,
                diurnal_bucket=diurnal_bucket,
                level=DriftLevel.INSUFFICIENT_DATA,
                drift_index=0.0,
                quantile_shift=0.0,
                histogram_divergence=0.0,
                dispersion_ratio=1.0,
                reference_count=len(ref),
                active_count=len(act),
                degradation_reason=reason,
                cutoff_event_ms=cutoff_event_ms,
                cache_rebuilds=cache_rebuilds,
            )

        ref_ord = sorted(ref)
        act_ord = sorted(act)
        ref_med = _sorted_quantile(ref_ord, 0.5)
        act_med = _sorted_quantile(act_ord, 0.5)
        ref_std = _shifted_std(ref_ord)
        act_std = _shifted_std(act_ord)

        ref_const = ref_std <= _CONST_EPS * max(1.0, abs(ref_med))
        act_const = act_std <= _CONST_EPS * max(1.0, abs(act_med))

        if ref_const and act_const:
            gap = abs(act_med - ref_med)
            if gap <= _CONST_EPS * max(1.0, abs(ref_med)):
                return DriftAssessment(
                    segment_id=policy.segment_id,
                    policy_version=policy.active_version,
                    epoch_token=policy.epoch_token,
                    diurnal_bucket=diurnal_bucket,
                    level=DriftLevel.CONSTANT_SIGNAL,
                    drift_index=0.0,
                    quantile_shift=0.0,
                    histogram_divergence=0.0,
                    dispersion_ratio=1.0,
                    reference_count=len(ref),
                    active_count=len(act),
                    degradation_reason="zero_variance_stationary_channel",
                    cutoff_event_ms=cutoff_event_ms,
                    cache_rebuilds=cache_rebuilds,
                )
            shift = gap / max(policy.params.pressure_span_kpa, 0.25)
            level = (
                DriftLevel.DRIFT_CRITICAL
                if shift >= policy.params.drift_critical_limit
                else (DriftLevel.DRIFT_WARN if shift >= policy.params.drift_warn_limit else DriftLevel.STABLE)
            )
            return DriftAssessment(
                segment_id=policy.segment_id,
                policy_version=policy.active_version,
                epoch_token=policy.epoch_token,
                diurnal_bucket=diurnal_bucket,
                level=level,
                drift_index=min(5.0, shift),
                quantile_shift=shift,
                histogram_divergence=0.0,
                dispersion_ratio=1.0,
                reference_count=len(ref),
                active_count=len(act),
                degradation_reason="constant_level_step_change",
                cutoff_event_ms=cutoff_event_ms,
                cache_rebuilds=cache_rebuilds,
            )

        scale_den = max(ref_std, act_std, 0.25)
        q25_shift = abs(_sorted_quantile(act_ord, 0.25) - _sorted_quantile(ref_ord, 0.25))
        q50_shift = abs(act_med - ref_med)
        q75_shift = abs(_sorted_quantile(act_ord, 0.75) - _sorted_quantile(ref_ord, 0.75))
        quantile_shift = (0.25 * q25_shift + 0.50 * q50_shift + 0.25 * q75_shift) / scale_den

        hist_div = self._smoothed_symmetric_divergence(ref_ord, act_ord)
        disp_ratio = (act_std + 0.1) / (ref_std + 0.1)
        disp_penalty = abs(math.log(max(disp_ratio, 1e-6)))

        degradation_reason = "ok"
        if all(v < 0.0 for v in act_ord) or all(v > 0.0 for v in act_ord):
            degradation_reason = "one_sided_residual_window"

        drift_index = 0.45 * quantile_shift + 0.85 * hist_div + 0.20 * disp_penalty
        if drift_index >= policy.params.drift_critical_limit:
            level = DriftLevel.DRIFT_CRITICAL
        elif drift_index >= policy.params.drift_warn_limit:
            level = DriftLevel.DRIFT_WARN
        else:
            level = DriftLevel.STABLE

        return DriftAssessment(
            segment_id=policy.segment_id,
            policy_version=policy.active_version,
            epoch_token=policy.epoch_token,
            diurnal_bucket=diurnal_bucket,
            level=level,
            drift_index=drift_index,
            quantile_shift=quantile_shift,
            histogram_divergence=hist_div,
            dispersion_ratio=disp_ratio,
            reference_count=len(ref),
            active_count=len(act),
            degradation_reason=degradation_reason,
            cutoff_event_ms=cutoff_event_ms,
            cache_rebuilds=cache_rebuilds,
        )

    def evaluate_as_of(
        self,
        policy: SegmentPolicyRecord,
        *,
        cutoff_event_ms: int | None = None,
        cutoff_arrival_ms: int | None = None,
        diurnal_bucket: DiurnalBucket | None = None,
    ) -> DriftAssessment:
        buf = self._sync_buffer(policy)
        candidates = list(buf.points.values())
        if cutoff_event_ms is not None:
            arrival_cap = cutoff_event_ms if cutoff_arrival_ms is None else cutoff_arrival_ms
            candidates = [
                pt
                for pt in candidates
                if pt.event_time_ms <= cutoff_event_ms and pt.arrival_time_ms <= arrival_cap
            ]
        elif cutoff_arrival_ms is not None:
            candidates = [pt for pt in candidates if pt.arrival_time_ms <= cutoff_arrival_ms]

        chosen_bucket = diurnal_bucket or DiurnalBucket.ALL_HOURS
        if diurnal_bucket is not None and diurnal_bucket != DiurnalBucket.ALL_HOURS:
            bucket_points = [pt for pt in candidates if pt.diurnal_bucket == diurnal_bucket]
            if len(bucket_points) >= 2 * self._min_samples:
                candidates = bucket_points
            else:
                chosen_bucket = DiurnalBucket.ALL_HOURS

        candidates.sort(key=lambda pt: (pt.event_time_ms, pt.arrival_time_ms, pt.reading_id))
        values = [pt.value for pt in candidates]

        if len(values) < 2 * self._min_samples:
            mid = len(values) // 2
            ref_vals = values[:mid]
            act_vals = values[mid:]
        else:
            act_len = min(self._act_size, max(self._min_samples, len(values) // 3))
            act_vals = values[-act_len:]
            ref_vals = values[max(0, len(values) - act_len - self._ref_size): len(values) - act_len]

        return self.evaluate_windows(
            policy,
            ref_vals,
            act_vals,
            diurnal_bucket=chosen_bucket,
            cutoff_event_ms=cutoff_event_ms,
            cache_rebuilds=buf.cache_rebuilds,
        )

    def invalidate_segment(self, segment_id: str) -> None:
        self._buffers.pop(segment_id, None)
