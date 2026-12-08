from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gas_grid_pressure.grid_baseline_sqlite import (
    AuditSampleRecord,
    DispatchTicketRecord,
    GridBaselineStore,
    OptimisticLockError,
    PolicyNotFoundError,
    PolicyParams,
    VersionNotFoundError,
)


class TestGridBaselineSQLite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "grid.sqlite3"
        self.store = GridBaselineStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_wal_mode_enabled_and_health_snapshot(self) -> None:
        health = self.store.health_snapshot()
        self.assertEqual(health["wal_mode"], "wal")
        self.assertEqual(health["segment_count"], 0)
        self.store.ensure_segment_policy("SEG-WAL-01")
        self.assertEqual(self.store.health_snapshot()["segment_count"], 1)

    def test_optimistic_lock_update_and_conflict_rejection(self) -> None:
        v1 = self.store.ensure_segment_policy("SEG-LOCK-01", PolicyParams(season_tag="winter_peak"))
        self.assertEqual(v1.active_version, 1)

        v2 = self.store.update_segment_policy(
            "SEG-LOCK-01",
            expected_version=1,
            new_params=PolicyParams(season_tag="summer_valley", nominal_pressure_kpa=2.5),
            change_note="summer_switch",
        )
        self.assertEqual(v2.active_version, 2)
        self.assertNotEqual(v1.epoch_token, v2.epoch_token)

        # Stale expected_version=1 MUST raise OptimisticLockError.
        with self.assertRaises(OptimisticLockError):
            self.store.update_segment_policy(
                "SEG-LOCK-01",
                expected_version=1,
                new_params=PolicyParams(season_tag="autumn"),
                change_note="stale_write",
            )

    def test_policy_rollback_restores_target_params_with_new_epoch(self) -> None:
        v1 = self.store.ensure_segment_policy(
            "SEG-RB-01",
            PolicyParams(season_tag="winter_peak", nominal_pressure_kpa=3.3),
        )
        v2 = self.store.update_segment_policy(
            "SEG-RB-01",
            expected_version=v1.active_version,
            new_params=PolicyParams(season_tag="summer_valley", nominal_pressure_kpa=2.2),
            change_note="summer",
        )
        v3 = self.store.rollback_segment_policy(
            "SEG-RB-01",
            expected_version=v2.active_version,
            target_version=1,
            reason="cold_front",
        )
        self.assertEqual(v3.active_version, 3)
        self.assertEqual(v3.rolled_back_from, 1)
        self.assertEqual(v3.params.season_tag, "winter_peak")
        self.assertAlmostEqual(v3.params.nominal_pressure_kpa, 3.3, places=6)
        self.assertNotEqual(v3.epoch_token, v1.epoch_token)
        self.assertNotEqual(v3.epoch_token, v2.epoch_token)
        self.assertEqual(len(self.store.list_policy_history("SEG-RB-01")), 3)

        with self.assertRaises(VersionNotFoundError):
            self.store.rollback_segment_policy("SEG-RB-01", expected_version=3, target_version=99)

    def test_sample_withdrawal_bumps_epoch_and_excludes_from_causal_queries(self) -> None:
        pol = self.store.ensure_segment_policy("SEG-WD-01")
        for idx, (ev, arr, drop) in enumerate([(1000, 1010, 3.1), (2000, 2010, 8.9), (3000, 9000, 3.2)]):
            self.store.record_sample(
                AuditSampleRecord(
                    reading_id=f"s-{idx}",
                    segment_id="SEG-WD-01",
                    district_id="D-1",
                    event_time_ms=ev,
                    arrival_time_ms=arr,
                    pressure_drop_kpa=drop,
                    flow_m3h=100.0,
                    meter_state="observed",
                )
            )

        # Causal query at arrival cutoff 3500 excludes s-2 (arrived at 9000).
        causal = self.store.list_active_samples("SEG-WD-01", cutoff_event_ms=3500, cutoff_arrival_ms=3500)
        self.assertEqual([s.reading_id for s in causal], ["s-0", "s-1"])

        affected, new_epoch = self.store.withdraw_samples("SEG-WD-01", ["s-1"], reason="false_alarm")
        self.assertEqual(affected, 1)
        self.assertNotEqual(new_epoch, pol.epoch_token)
        remaining = self.store.list_active_samples("SEG-WD-01")
        self.assertEqual([s.reading_id for s in remaining], ["s-0", "s-2"])
        self.assertGreaterEqual(len(self.store.list_epoch_events("SEG-WD-01")), 2)

    def test_dispatch_ledger_idempotent_commit_and_filter(self) -> None:
        ticket = DispatchTicketRecord(
            idempotency_key="idem-abc-123",
            ticket_id="WO-SEG1-001",
            segment_id="SEG-LEDGER",
            policy_version=1,
            epoch_token="ep-1",
            severity="high",
            action_code="routine_patrol",
            calibrated_prob=0.68,
            drift_index=0.42,
            ood_flag=False,
            snapshot_json='{"note":"ok"}',
            created_at_ms=5000,
        )
        stored1, created1 = self.store.commit_dispatch_ticket(ticket)
        stored2, created2 = self.store.commit_dispatch_ticket(ticket)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(stored1.ticket_id, stored2.ticket_id)
        self.assertEqual(len(self.store.list_dispatches("SEG-LEDGER")), 1)

    def test_unknown_policy_lookup_and_invalid_params_rejected(self) -> None:
        with self.assertRaises(PolicyNotFoundError):
            self.store.get_segment_policy("SEG-MISSING")
        with self.assertRaises(ValueError):
            PolicyParams(pressure_span_kpa=0.0)
        with self.assertRaises(ValueError):
            PolicyParams(dispatch_threshold=0.9, urgent_threshold=0.5)


if __name__ == "__main__":
    unittest.main()
