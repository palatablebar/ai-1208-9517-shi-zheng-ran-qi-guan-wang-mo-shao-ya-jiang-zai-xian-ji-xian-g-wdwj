from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from gas_grid_pressure.district_bias_adjuster.contracts import DistrictStratumSummary
from gas_grid_pressure.grid_baseline_sqlite.contracts import SegmentPolicyRecord
from gas_grid_pressure.leak_prob_calibrator.contracts import (
    CalibrationBin,
    CalibrationError,
    LeakProbabilityEstimate,
    SegmentCalibratorState,
)
from gas_grid_pressure.unit_invariant_scaler.contracts import ScaledObservation

_PROB_EPS = 1e-12
_EXP_CLAMP = 700.0
_OOD_PROB_CAP_HIGH = 0.52
_OOD_PROB_CAP_LOW = 0.42


def stable_sigmoid(logit: float) -> float:
    """Numerically bounded logistic transform safe across arbitrarily large logits."""
    if not math.isfinite(logit):
        return 0.5
    if logit >= 0.0:
        z = math.exp(-min(logit, _EXP_CLAMP))
        val = 1.0 / (1.0 + z)
    else:
        z = math.exp(max(logit, -_EXP_CLAMP))
        val = z / (1.0 + z)
    return max(_PROB_EPS, min(1.0 - _PROB_EPS, val))


def stable_log_sum_exp(logits: Sequence[float]) -> float:
    if not logits:
        raise CalibrationError("logits sequence cannot be empty")
    finite = [float(v) for v in logits if math.isfinite(v)]
    if len(finite) != len(logits):
        raise CalibrationError("all logits must be finite")
    peak = max(finite)
    total = sum(math.exp(max(-_EXP_CLAMP, v - peak)) for v in finite)
    return peak + math.log(total)


def stable_softmax(logits: Sequence[float]) -> list[float]:
    lse = stable_log_sum_exp(logits)
    probs = [math.exp(max(-_EXP_CLAMP, float(v) - lse)) for v in logits]
    norm = sum(probs)
    if norm <= 0.0 or not math.isfinite(norm):
        return [1.0 / len(logits)] * len(logits)
    return [p / norm for p in probs]


def safe_binary_nll(prob: float, label: int) -> float:
    if label not in (0, 1):
        raise CalibrationError("binary label must be 0 or 1")
    p = max(_PROB_EPS, min(1.0 - _PROB_EPS, prob if math.isfinite(prob) else 0.5))
    return -math.log(p) if label == 1 else -math.log(1.0 - p)


@dataclass
class _SegmentCalibrationCache:
    version_key: tuple[int, str]
    bins: list[CalibrationBin] = field(default_factory=list)
    sample_count: int = 0
    ood_reject_count: int = 0
    cache_rebuilds: int = 0


class LeakProbCalibratorService:
    """Version-synchronized leak probability calibrator with out-of-distribution rejection."""

    def __init__(self, *, max_extreme_logit: float = 24.0, default_bins: int = 6) -> None:
        if max_extreme_logit <= 0.0:
            raise CalibrationError("max_extreme_logit must be positive")
        self._max_extreme_logit = max_extreme_logit
        self._default_bins = max(2, default_bins)
        self._caches: dict[str, _SegmentCalibrationCache] = {}

    def _sync_cache(self, policy: SegmentPolicyRecord) -> _SegmentCalibrationCache:
        seg = policy.segment_id
        vkey = policy.version_key()
        existing = self._caches.get(seg)
        if existing is None:
            fresh = _SegmentCalibrationCache(version_key=vkey, cache_rebuilds=1)
            self._caches[seg] = fresh
            return fresh
        if existing.version_key != vkey:
            fresh = _SegmentCalibrationCache(version_key=vkey, cache_rebuilds=existing.cache_rebuilds + 1)
            self._caches[seg] = fresh
            return fresh
        return existing

    def fit_reliability_curve(
        self,
        policy: SegmentPolicyRecord,
        raw_logits: Sequence[float],
        labels: Sequence[int],
        *,
        num_bins: int | None = None,
    ) -> SegmentCalibratorState:
        if len(raw_logits) != len(labels):
            raise CalibrationError("raw_logits and labels must have matching lengths")
        if not raw_logits:
            raise CalibrationError("cannot fit reliability curve on empty dataset")

        cache = self._sync_cache(policy)
        pairs = sorted(
            (stable_sigmoid(float(s)), 1 if int(y) > 0 else 0)
            for s, y in zip(raw_logits, labels)
            if math.isfinite(s)
        )
        if not pairs:
            raise CalibrationError("no finite logits available for reliability fitting")

        bins_k = max(2, min(num_bins or self._default_bins, len(pairs)))
        chunk = max(1, math.ceil(len(pairs) / bins_k))
        pools: list[list[float]] = []
        for idx in range(0, len(pairs), chunk):
            grp = pairs[idx: idx + chunk]
            lo = grp[0][0]
            hi = grp[-1][0]
            pos = float(sum(y for _, y in grp))
            cnt = float(len(grp))
            pools.append([lo, hi, pos, cnt])

        # Enforce monotone non-decreasing empirical rates across adjacent probability intervals.
        merged: list[list[float]] = []
        for pool in pools:
            merged.append(pool)
            while len(merged) >= 2:
                prev = merged[-2]
                curr = merged[-1]
                prev_rate = (prev[2] + 0.5) / (prev[3] + 1.0)
                curr_rate = (curr[2] + 0.5) / (curr[3] + 1.0)
                if prev_rate <= curr_rate:
                    break
                merged.pop()
                merged[-1] = [prev[0], curr[1], prev[2] + curr[2], prev[3] + curr[3]]

        cal_bins: list[CalibrationBin] = []
        for lo, hi, pos, cnt in merged:
            rate = max(_PROB_EPS, min(1.0 - _PROB_EPS, (pos + 0.5) / (cnt + 1.0)))
            cal_bins.append(
                CalibrationBin(
                    lower_bound=lo,
                    upper_bound=hi,
                    empirical_rate=rate,
                    sample_count=int(cnt),
                )
            )

        cache.bins = cal_bins
        cache.sample_count = len(pairs)
        return self.get_state(policy)

    @staticmethod
    def _map_through_bins(prob: float, bins: list[CalibrationBin]) -> float:
        if not bins:
            return prob
        if prob <= bins[0].lower_bound:
            return bins[0].empirical_rate
        if prob >= bins[-1].upper_bound:
            return bins[-1].empirical_rate
        for idx, b in enumerate(bins):
            if b.lower_bound <= prob <= b.upper_bound:
                return b.empirical_rate
            if idx + 1 < len(bins) and b.upper_bound < prob < bins[idx + 1].lower_bound:
                nxt = bins[idx + 1]
                span = nxt.lower_bound - b.upper_bound
                frac = 0.0 if span <= 1e-12 else (prob - b.upper_bound) / span
                return b.empirical_rate + frac * (nxt.empirical_rate - b.empirical_rate)
        return bins[-1].empirical_rate

    def score_observation(
        self,
        policy: SegmentPolicyRecord,
        scaled: ScaledObservation,
        *,
        district_residual_kpa: float = 0.0,
        district_summary: DistrictStratumSummary | None = None,
        extra_logit_override: float | None = None,
    ) -> LeakProbabilityEstimate:
        if scaled.segment_id != policy.segment_id:
            raise CalibrationError(
                f"Segment mismatch: scaled {scaled.segment_id} vs policy {policy.segment_id}"
            )
        cache = self._sync_cache(policy)

        flow_log = math.log(max(scaled.normalized_flow_ratio, 1e-3))
        residual_z = district_residual_kpa / max(policy.params.pressure_span_kpa, 1e-3)
        age_boost = 0.0
        if district_summary is not None and district_summary.pipe_age_mean > 20.0:
            age_boost = min(0.8, (district_summary.pipe_age_mean - 20.0) * 0.025)

        if extra_logit_override is not None:
            raw_logit = float(extra_logit_override)
        else:
            raw_logit = (
                0.55 * scaled.standardized_drop
                + 0.45 * scaled.policy_deviation_z
                + 0.30 * residual_z
                - 0.20 * flow_log
                + age_boost
            )

        scaled_logit = policy.params.leak_logit_scale * raw_logit + policy.params.leak_logit_shift
        uncal_prob = stable_sigmoid(raw_logit)
        param_prob = stable_sigmoid(scaled_logit)
        cal_prob = self._map_through_bins(param_prob, cache.bins) if cache.bins else param_prob

        ood_reasons: list[str] = []
        ood_distance = math.sqrt(
            (scaled.standardized_drop ** 2)
            + (0.5 * scaled.policy_deviation_z) ** 2
            + (1.5 * flow_log) ** 2
            + (0.5 * residual_z) ** 2
        )
        if not math.isfinite(raw_logit) or not math.isfinite(ood_distance):
            ood_reasons.append("non_finite_hydraulic_score")
            ood_distance = policy.params.ood_distance_limit * 2.0
        if ood_distance > policy.params.ood_distance_limit:
            ood_reasons.append("envelope_distance_exceeded")
        if scaled.transient_clipped:
            ood_reasons.append("transient_valve_spike_clipped")
        if scaled.raw_drop_kpa < -1.5:
            ood_reasons.append("reverse_pressure_gradient")
        if abs(raw_logit) > self._max_extreme_logit:
            ood_reasons.append("extreme_raw_score_excursion")

        ood_flag = bool(ood_reasons)
        confidence_capped = False
        if ood_flag:
            cache.ood_reject_count += 1
            if cal_prob > _OOD_PROB_CAP_HIGH:
                cal_prob = _OOD_PROB_CAP_HIGH
                confidence_capped = True
            elif cal_prob < _OOD_PROB_CAP_LOW and "extreme_raw_score_excursion" in ood_reasons:
                cal_prob = _OOD_PROB_CAP_LOW
                confidence_capped = True

        regime_logits = [
            -abs(scaled.standardized_drop),
            0.5 * scaled_logit - 0.3,
            scaled_logit,
            1.4 * (ood_distance - policy.params.ood_distance_limit) if ood_flag else -4.0,
        ]
        regime_probs = stable_softmax(regime_logits)
        regimes = {
            "normal_operation": regime_probs[0],
            "minor_seepage": regime_probs[1],
            "active_leak": regime_probs[2],
            "sensor_anomaly": regime_probs[3],
        }

        return LeakProbabilityEstimate(
            reading_id=scaled.reading_id,
            segment_id=policy.segment_id,
            policy_version=policy.active_version,
            epoch_token=policy.epoch_token,
            raw_logit=raw_logit,
            uncalibrated_prob=uncal_prob,
            calibrated_prob=cal_prob,
            ood_flag=ood_flag,
            ood_distance=ood_distance,
            ood_reasons=tuple(ood_reasons),
            confidence_capped=confidence_capped,
            regime_probabilities=regimes,
            expected_calibration_gap=abs(cal_prob - uncal_prob),
        )

    def get_state(self, policy: SegmentPolicyRecord) -> SegmentCalibratorState:
        cache = self._sync_cache(policy)
        return SegmentCalibratorState(
            segment_id=policy.segment_id,
            policy_version=policy.active_version,
            epoch_token=policy.epoch_token,
            bin_count=len(cache.bins),
            calibration_samples=cache.sample_count,
            ood_reject_count=cache.ood_reject_count,
            cache_rebuilds=cache.cache_rebuilds,
        )

    def invalidate_segment(self, segment_id: str) -> None:
        self._caches.pop(segment_id, None)
