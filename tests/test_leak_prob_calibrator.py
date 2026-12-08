from __future__ import annotations

import math
import unittest

from gas_grid_pressure.grid_baseline_sqlite import PolicyParams, SegmentPolicyRecord
from gas_grid_pressure.leak_prob_calibrator import (
    CalibrationError,
    LeakProbCalibratorService,
    safe_binary_nll,
    stable_log_sum_exp,
    stable_sigmoid,
    stable_softmax,
)
from gas_grid_pressure.unit_invariant_scaler import ScaledObservation


def _pol(version: int = 1, epoch: str = "ep-1") -> SegmentPolicyRecord:
    return SegmentPolicyRecord(
        segment_id="SEG-CAL",
        active_version=version,
        epoch_token=epoch,
        params=PolicyParams(ood_distance_limit=5.5),
        updated_at_ms=1000,
        change_note="test",
    )


def _scaled(
    pol: SegmentPolicyRecord,
    *,
    std_drop: float = 0.8,
    pol_z: float = 0.6,
    flow_ratio: float = 1.0,
    clipped: bool = False,
    raw_drop: float = 3.4,
) -> ScaledObservation:
    return ScaledObservation(
        reading_id="obs-1",
        segment_id=pol.segment_id,
        policy_version=pol.active_version,
        epoch_token=pol.epoch_token,
        raw_drop_kpa=raw_drop,
        damped_drop_kpa=raw_drop,
        standardized_drop=std_drop,
        policy_deviation_z=pol_z,
        robust_dispersion=0.4,
        transient_clipped=clipped,
        is_constant_baseline=False,
        normalized_flow_ratio=flow_ratio,
        reference_center=3.2,
        reference_scale=0.4,
    )


class TestLeakProbCalibrator(unittest.TestCase):
    def test_extreme_logit_overflow_and_underflow_stability(self) -> None:
        for extreme in (-100000.0, -1000.0, -709.0, 0.0, 709.0, 1000.0, 100000.0):
            p = stable_sigmoid(extreme)
            self.assertTrue(math.isfinite(p))
            self.assertGreater(p, 0.0)
            self.assertLess(p, 1.0)

        lse_hi = stable_log_sum_exp([10000.0, 9999.0, -10000.0])
        self.assertTrue(math.isfinite(lse_hi))
        self.assertAlmostEqual(lse_hi, 10000.0 + math.log(1.0 + math.exp(-1.0)), places=6)

        lse_lo = stable_log_sum_exp([-10000.0, -10001.0])
        self.assertTrue(math.isfinite(lse_lo))
        self.assertAlmostEqual(lse_lo, -10000.0 + math.log(1.0 + math.exp(-1.0)), places=6)

        probs = stable_softmax([5000.0, 4999.0, -5000.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertTrue(all(math.isfinite(x) for x in probs))

        self.assertTrue(math.isfinite(safe_binary_nll(0.0, 1)))
        self.assertTrue(math.isfinite(safe_binary_nll(1.0, 0)))

    def test_monotone_reliability_calibration_corrects_overconfident_raw_scores(self) -> None:
        svc = LeakProbCalibratorService()
        pol = _pol()
        # Simulate an overconfident raw detector: raw logits around +3..+5 only correspond to ~35% real leaks.
        logits = [-4.0, -3.0, -2.0, -1.0, 0.0, 0.5, 1.5, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]
        labels = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1]
        state = svc.fit_reliability_curve(pol, logits, labels, num_bins=4)
        self.assertGreaterEqual(state.bin_count, 2)

        est_low = svc.score_observation(pol, _scaled(pol, std_drop=-1.0), extra_logit_override=-2.0)
        est_high = svc.score_observation(pol, _scaled(pol, std_drop=2.0), extra_logit_override=4.0)
        self.assertLessEqual(est_low.calibrated_prob, est_high.calibrated_prob)
        # Calibrated probability should not claim 98% certainty when empirical rate is ~40%.
        self.assertGreater(est_high.uncalibrated_prob, 0.95)
        self.assertLess(est_high.calibrated_prob, 0.80)

    def test_ood_envelope_excursion_caps_overconfident_probability(self) -> None:
        svc = LeakProbCalibratorService()
        pol = _pol()
        extreme_obs = _scaled(pol, std_drop=9.5, pol_z=8.0, flow_ratio=0.05, clipped=True)
        est = svc.score_observation(pol, extreme_obs, extra_logit_override=500.0)
        self.assertTrue(est.ood_flag)
        self.assertTrue(est.confidence_capped)
        self.assertLessEqual(est.calibrated_prob, 0.52)
        self.assertIn("envelope_distance_exceeded", est.ood_reasons)
        self.assertIn("transient_valve_spike_clipped", est.ood_reasons)
        self.assertAlmostEqual(sum(est.regime_probabilities.values()), 1.0, places=6)

    def test_reverse_pressure_gradient_triggers_ood_flag(self) -> None:
        svc = LeakProbCalibratorService()
        pol = _pol()
        rev_obs = _scaled(pol, std_drop=-1.2, pol_z=-1.0, raw_drop=-2.5)
        est = svc.score_observation(pol, rev_obs)
        self.assertTrue(est.ood_flag)
        self.assertIn("reverse_pressure_gradient", est.ood_reasons)

    def test_policy_version_change_invalidates_fitted_calibration_bins(self) -> None:
        svc = LeakProbCalibratorService()
        pol1 = _pol(version=1, epoch="ep-1")
        svc.fit_reliability_curve(pol1, [-2.0, -1.0, 1.0, 2.0, 3.0, 4.0], [0, 0, 0, 1, 1, 1])
        st1 = svc.get_state(pol1)
        self.assertGreater(st1.bin_count, 0)
        self.assertEqual(st1.cache_rebuilds, 1)

        pol2 = _pol(version=2, epoch="ep-2")
        st2 = svc.get_state(pol2)
        self.assertEqual(st2.bin_count, 0)
        self.assertEqual(st2.calibration_samples, 0)
        self.assertEqual(st2.cache_rebuilds, 2)

    def test_invalid_calibration_inputs_raise_typed_error(self) -> None:
        svc = LeakProbCalibratorService()
        pol = _pol()
        with self.assertRaises(CalibrationError):
            svc.fit_reliability_curve(pol, [1.0, 2.0], [1])
        with self.assertRaises(CalibrationError):
            stable_log_sum_exp([])
        with self.assertRaises(CalibrationError):
            safe_binary_nll(0.5, 2)


if __name__ == "__main__":
    unittest.main()
