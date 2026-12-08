from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

from gas_grid_pressure.district_bias_adjuster.contracts import (
    BiasAdjustmentError,
    CitywideBiasReport,
    DistrictStratumSummary,
)
from gas_grid_pressure.meter_telemetry_intake.contracts import (
    MeterObservationState,
    NormalizedMeterReading,
)
from gas_grid_pressure.pressure_online_stats.contracts import RunningMomentSnapshot


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class DistrictBiasAdjusterService:
    """Corrects district meter coverage bias and shrinks noisy low-sample terminal branches."""

    def __init__(
        self,
        *,
        min_propensity: float = 0.08,
        max_weight_ratio: float = 12.0,
        prior_pseudo_count: float = 8.0,
    ) -> None:
        if not (0.0 < min_propensity <= 1.0):
            raise BiasAdjustmentError("min_propensity must lie in (0, 1]")
        if max_weight_ratio < 1.0:
            raise BiasAdjustmentError("max_weight_ratio must be >= 1.0")
        if prior_pseudo_count <= 0.0:
            raise BiasAdjustmentError("prior_pseudo_count must be positive")
        self._min_propensity = min_propensity
        self._max_weight_ratio = max_weight_ratio
        self._prior_pseudo = prior_pseudo_count

    def _stabilized_weights(self, propensities: list[float]) -> list[float]:
        raw_weights = [1.0 / max(self._min_propensity, min(1.0, p)) for p in propensities]
        med_weight = max(1.0, _median(raw_weights))
        cap = med_weight * self._max_weight_ratio
        return [min(w, cap) for w in raw_weights]

    @staticmethod
    def _effective_sample_size(weights: list[float]) -> float:
        sum_w = sum(weights)
        sum_w2 = sum(w * w for w in weights)
        if sum_w2 <= 0.0:
            return 0.0
        return (sum_w * sum_w) / sum_w2

    @staticmethod
    def _weighted_mean_and_var(values: list[float], weights: list[float]) -> tuple[float, float]:
        sum_w = sum(weights)
        if sum_w <= 0.0 or not values:
            return (0.0, 0.0)
        anchor = values[0]
        w_mean_off = sum(w * (v - anchor) for v, w in zip(values, weights)) / sum_w
        w_var = sum(w * ((v - anchor - w_mean_off) ** 2) for v, w in zip(values, weights)) / sum_w
        return (anchor + w_mean_off, max(0.0, w_var))

    def analyze_districts(
        self,
        readings: Iterable[NormalizedMeterReading],
        prior_snapshot: RunningMomentSnapshot | None = None,
    ) -> CitywideBiasReport:
        valid = [
            item
            for item in readings
            if item.meter_state == MeterObservationState.OBSERVED and item.pressure_drop_kpa is not None
        ]
        if not valid:
            fallback_mean = 0.0 if prior_snapshot is None else prior_snapshot.mean
            return CitywideBiasReport(
                global_raw_mean=fallback_mean,
                global_ipw_mean=fallback_mean,
                global_between_variance=0.0,
                total_samples=0,
                total_effective_samples=0.0,
                strata={},
            )

        all_drops = [float(item.pressure_drop_kpa) for item in valid if item.pressure_drop_kpa is not None]
        all_props = [item.reporting_propensity for item in valid]
        all_weights = self._stabilized_weights(all_props)

        global_raw_mean = sum(all_drops) / len(all_drops)
        global_ipw_mean, _ = self._weighted_mean_and_var(all_drops, all_weights)
        total_ess = self._effective_sample_size(all_weights)

        by_district: dict[str, list[tuple[NormalizedMeterReading, float]]] = defaultdict(list)
        for item, weight in zip(valid, all_weights):
            by_district[item.district_id].append((item, weight))

        provisional: dict[str, tuple[float, float, float, float, float, float, int]] = {}
        district_means: list[float] = []
        district_weights: list[float] = []

        for district_id, entries in sorted(by_district.items()):
            drops = [float(r.pressure_drop_kpa) for r, _ in entries if r.pressure_drop_kpa is not None]
            weights = [w for _, w in entries]
            props = [r.reporting_propensity for r, _ in entries]
            ages = [float(r.pipe_age_years) for r, _ in entries]
            raw_mean = sum(drops) / len(drops)
            ipw_mean, within_var = self._weighted_mean_and_var(drops, weights)
            ess = self._effective_sample_size(weights)
            provisional[district_id] = (
                raw_mean,
                ipw_mean,
                within_var,
                ess,
                sum(props) / len(props),
                max(weights),
                len(drops),
            )
            district_means.append(ipw_mean)
            district_weights.append(max(1.0, ess))
            _ = ages

        if len(district_means) >= 2:
            _, between_var = self._weighted_mean_and_var(district_means, district_weights)
        elif prior_snapshot is not None and prior_snapshot.count >= 2:
            between_var = max(0.0, prior_snapshot.population_variance)
        else:
            between_var = 0.0

        prior_center = global_ipw_mean
        if prior_snapshot is not None and prior_snapshot.count >= 10 and total_ess < 4.0:
            prior_center = 0.5 * global_ipw_mean + 0.5 * prior_snapshot.mean

        strata: dict[str, DistrictStratumSummary] = {}
        for district_id, entries in sorted(by_district.items()):
            raw_mean, ipw_mean, within_var, ess, mean_prop, max_w, count = provisional[district_id]
            age_mean = sum(r.pipe_age_years for r, _ in entries) / len(entries)
            if between_var > 1e-9 and within_var > 1e-9:
                # Apply small-sample correction so tiny branches do not understate within-group variance.
                adj_within = within_var * (count / (count - 1.0)) if count > 1 else within_var
                variance_ratio = adj_within / between_var
                effective_prior_k = max(self._prior_pseudo * 0.6, min(self._prior_pseudo * 4.0, variance_ratio))
            else:
                effective_prior_k = self._prior_pseudo

            shrink_w = ess / (ess + effective_prior_k) if (ess + effective_prior_k) > 0.0 else 0.0
            shrunk_mean = shrink_w * ipw_mean + (1.0 - shrink_w) * prior_center
            strata[district_id] = DistrictStratumSummary(
                district_id=district_id,
                sample_count=count,
                effective_sample_size=ess,
                raw_mean_drop=raw_mean,
                ipw_mean_drop=ipw_mean,
                shrunk_mean_drop=shrunk_mean,
                shrinkage_weight=shrink_w,
                mean_propensity=mean_prop,
                max_applied_weight=max_w,
                pipe_age_mean=age_mean,
                coverage_bias_delta=ipw_mean - raw_mean,
            )

        return CitywideBiasReport(
            global_raw_mean=global_raw_mean,
            global_ipw_mean=global_ipw_mean,
            global_between_variance=between_var,
            total_samples=len(valid),
            total_effective_samples=total_ess,
            strata=strata,
        )

    @staticmethod
    def compute_district_residual(
        reading: NormalizedMeterReading,
        report: CitywideBiasReport,
    ) -> float:
        if reading.meter_state != MeterObservationState.OBSERVED or reading.pressure_drop_kpa is None:
            return 0.0
        stratum = report.strata.get(reading.district_id)
        baseline = report.global_ipw_mean if stratum is None else stratum.shrunk_mean_drop
        residual = reading.pressure_drop_kpa - baseline
        return 0.0 if not math.isfinite(residual) else residual
