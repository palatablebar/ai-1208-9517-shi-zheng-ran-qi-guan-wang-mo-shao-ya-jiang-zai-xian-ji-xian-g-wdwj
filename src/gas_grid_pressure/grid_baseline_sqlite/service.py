from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterable

from gas_grid_pressure.grid_baseline_sqlite.contracts import (
    AuditSampleRecord,
    DispatchTicketRecord,
    EpochEventRecord,
    OptimisticLockError,
    PolicyNotFoundError,
    PolicyParams,
    SegmentPolicyRecord,
    VersionNotFoundError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _make_epoch_token(segment_id: str, version: int, seq: int, reason: str) -> str:
    digest = hashlib.sha256(f"{segment_id}:{version}:{seq}:{reason}".encode("utf-8")).hexdigest()[:12]
    return f"ep-v{version}-{seq}-{digest}"


class GridBaselineStore:
    """SQLite WAL repository for segment policies, cache epochs, audit samples, and dispatch tickets."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self.initialize_schema()

    def _configure_connection(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA foreign_keys=ON")

    def initialize_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS segment_policies (
                    segment_id TEXT PRIMARY KEY,
                    active_version INTEGER NOT NULL,
                    epoch_seq INTEGER NOT NULL,
                    epoch_token TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    change_note TEXT NOT NULL,
                    rolled_back_from INTEGER
                );

                CREATE TABLE IF NOT EXISTS policy_version_history (
                    segment_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    epoch_token TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    created_by TEXT NOT NULL,
                    change_note TEXT NOT NULL,
                    rolled_back_from INTEGER,
                    PRIMARY KEY (segment_id, version)
                );

                CREATE TABLE IF NOT EXISTS baseline_cache_epochs (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    segment_id TEXT NOT NULL,
                    epoch_token TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    invalidated_at_ms INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_epochs_segment
                    ON baseline_cache_epochs (segment_id, event_id DESC);

                CREATE TABLE IF NOT EXISTS sample_audit_log (
                    reading_id TEXT PRIMARY KEY,
                    segment_id TEXT NOT NULL,
                    district_id TEXT NOT NULL,
                    event_time_ms INTEGER NOT NULL,
                    arrival_time_ms INTEGER NOT NULL,
                    pressure_drop_kpa REAL,
                    flow_m3h REAL,
                    meter_state TEXT NOT NULL,
                    withdrawn INTEGER NOT NULL DEFAULT 0,
                    withdrawn_reason TEXT NOT NULL DEFAULT '',
                    recorded_at_ms INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_samples_segment_event
                    ON sample_audit_log (segment_id, withdrawn, event_time_ms, arrival_time_ms);

                CREATE TABLE IF NOT EXISTS dispatch_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    ticket_id TEXT NOT NULL UNIQUE,
                    segment_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    epoch_token TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    action_code TEXT NOT NULL,
                    calibrated_prob REAL NOT NULL,
                    drift_index REAL NOT NULL,
                    ood_flag INTEGER NOT NULL,
                    snapshot_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_dispatch_segment_created
                    ON dispatch_ledger (segment_id, created_at_ms DESC);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def health_snapshot(self) -> dict[str, object]:
        with self._lock:
            wal_mode = str(self._conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            seg_count = int(self._conn.execute("SELECT COUNT(*) FROM segment_policies").fetchone()[0])
            sample_count = int(self._conn.execute("SELECT COUNT(*) FROM sample_audit_log").fetchone()[0])
            dispatch_count = int(self._conn.execute("SELECT COUNT(*) FROM dispatch_ledger").fetchone()[0])
            return {
                "wal_mode": wal_mode,
                "db_path": str(self._db_path),
                "segment_count": seg_count,
                "sample_count": sample_count,
                "dispatch_count": dispatch_count,
            }

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> SegmentPolicyRecord:
        params = PolicyParams.from_dict(json.loads(row["params_json"]))
        return SegmentPolicyRecord(
            segment_id=row["segment_id"],
            active_version=int(row["active_version"]),
            epoch_token=row["epoch_token"],
            params=params,
            updated_at_ms=int(row["updated_at_ms"]),
            change_note=row["change_note"],
            rolled_back_from=None if row["rolled_back_from"] is None else int(row["rolled_back_from"]),
        )

    def ensure_segment_policy(
        self,
        segment_id: str,
        params: PolicyParams | None = None,
        change_note: str = "initial_baseline",
        actor: str = "system",
    ) -> SegmentPolicyRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM segment_policies WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()
            if row is not None:
                return self._row_to_policy(row)
            chosen = params or PolicyParams()
            now = _now_ms()
            epoch_token = _make_epoch_token(segment_id, 1, 1, change_note)
            params_json = json.dumps(chosen.to_dict(), sort_keys=True)
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO segment_policies
                        (segment_id, active_version, epoch_seq, epoch_token, params_json,
                         updated_at_ms, change_note, rolled_back_from)
                    VALUES (?, 1, 1, ?, ?, ?, ?, NULL)
                    """,
                    (segment_id, epoch_token, params_json, now, change_note),
                )
                self._conn.execute(
                    """
                    INSERT INTO policy_version_history
                        (segment_id, version, epoch_token, params_json, created_at_ms,
                         created_by, change_note, rolled_back_from)
                    VALUES (?, 1, ?, ?, ?, ?, ?, NULL)
                    """,
                    (segment_id, epoch_token, params_json, now, actor, change_note),
                )
                self._conn.execute(
                    """
                    INSERT INTO baseline_cache_epochs
                        (segment_id, epoch_token, policy_version, reason, invalidated_at_ms)
                    VALUES (?, ?, 1, ?, ?)
                    """,
                    (segment_id, epoch_token, change_note, now),
                )
            return self.get_segment_policy(segment_id)

    def get_segment_policy(self, segment_id: str) -> SegmentPolicyRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM segment_policies WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"Unknown gas segment policy: {segment_id}")
            return self._row_to_policy(row)

    def list_policy_history(self, segment_id: str) -> list[SegmentPolicyRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT segment_id, version AS active_version, epoch_token, params_json,
                       created_at_ms AS updated_at_ms, change_note, rolled_back_from
                FROM policy_version_history
                WHERE segment_id = ?
                ORDER BY version ASC
                """,
                (segment_id,),
            ).fetchall()
            return [self._row_to_policy(r) for r in rows]

    def update_segment_policy(
        self,
        segment_id: str,
        expected_version: int,
        new_params: PolicyParams,
        change_note: str,
        actor: str = "operator",
    ) -> SegmentPolicyRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_version, epoch_seq FROM segment_policies WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"Unknown gas segment policy: {segment_id}")
            current_version = int(row["active_version"])
            if current_version != expected_version:
                raise OptimisticLockError(
                    f"Segment {segment_id} version mismatch: expected {expected_version}, active {current_version}"
                )
            next_version = current_version + 1
            next_seq = int(row["epoch_seq"]) + 1
            now = _now_ms()
            epoch_token = _make_epoch_token(segment_id, next_version, next_seq, change_note)
            params_json = json.dumps(new_params.to_dict(), sort_keys=True)
            with self._conn:
                cur = self._conn.execute(
                    """
                    UPDATE segment_policies
                    SET active_version = ?, epoch_seq = ?, epoch_token = ?, params_json = ?,
                        updated_at_ms = ?, change_note = ?, rolled_back_from = NULL
                    WHERE segment_id = ? AND active_version = ?
                    """,
                    (next_version, next_seq, epoch_token, params_json, now, change_note, segment_id, expected_version),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Concurrent update conflict on segment {segment_id}")
                self._conn.execute(
                    """
                    INSERT INTO policy_version_history
                        (segment_id, version, epoch_token, params_json, created_at_ms,
                         created_by, change_note, rolled_back_from)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (segment_id, next_version, epoch_token, params_json, now, actor, change_note),
                )
                self._conn.execute(
                    """
                    INSERT INTO baseline_cache_epochs
                        (segment_id, epoch_token, policy_version, reason, invalidated_at_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (segment_id, epoch_token, next_version, f"policy_update:{change_note}", now),
                )
            return self.get_segment_policy(segment_id)

    def rollback_segment_policy(
        self,
        segment_id: str,
        expected_version: int,
        target_version: int,
        reason: str = "rollback_to_stable",
        actor: str = "operator",
    ) -> SegmentPolicyRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_version, epoch_seq FROM segment_policies WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"Unknown gas segment policy: {segment_id}")
            current_version = int(row["active_version"])
            if current_version != expected_version:
                raise OptimisticLockError(
                    f"Rollback lock mismatch on {segment_id}: expected {expected_version}, active {current_version}"
                )
            hist = self._conn.execute(
                "SELECT params_json FROM policy_version_history WHERE segment_id = ? AND version = ?",
                (segment_id, target_version),
            ).fetchone()
            if hist is None:
                raise VersionNotFoundError(f"Segment {segment_id} has no version {target_version}")
            next_version = current_version + 1
            next_seq = int(row["epoch_seq"]) + 1
            now = _now_ms()
            epoch_token = _make_epoch_token(segment_id, next_version, next_seq, f"rb-{target_version}-{reason}")
            params_json = hist["params_json"]
            note = f"rollback_to_v{target_version}:{reason}"
            with self._conn:
                cur = self._conn.execute(
                    """
                    UPDATE segment_policies
                    SET active_version = ?, epoch_seq = ?, epoch_token = ?, params_json = ?,
                        updated_at_ms = ?, change_note = ?, rolled_back_from = ?
                    WHERE segment_id = ? AND active_version = ?
                    """,
                    (
                        next_version,
                        next_seq,
                        epoch_token,
                        params_json,
                        now,
                        note,
                        target_version,
                        segment_id,
                        expected_version,
                    ),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Concurrent rollback conflict on segment {segment_id}")
                self._conn.execute(
                    """
                    INSERT INTO policy_version_history
                        (segment_id, version, epoch_token, params_json, created_at_ms,
                         created_by, change_note, rolled_back_from)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (segment_id, next_version, epoch_token, params_json, now, actor, note, target_version),
                )
                self._conn.execute(
                    """
                    INSERT INTO baseline_cache_epochs
                        (segment_id, epoch_token, policy_version, reason, invalidated_at_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (segment_id, epoch_token, next_version, note, now),
                )
            return self.get_segment_policy(segment_id)

    def record_sample(self, sample: AuditSampleRecord) -> bool:
        with self._lock:
            now = sample.recorded_at_ms or _now_ms()
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO sample_audit_log
                        (reading_id, segment_id, district_id, event_time_ms, arrival_time_ms,
                         pressure_drop_kpa, flow_m3h, meter_state, withdrawn, withdrawn_reason, recorded_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sample.reading_id,
                        sample.segment_id,
                        sample.district_id,
                        sample.event_time_ms,
                        sample.arrival_time_ms,
                        sample.pressure_drop_kpa,
                        sample.flow_m3h,
                        sample.meter_state,
                        1 if sample.withdrawn else 0,
                        sample.withdrawn_reason,
                        now,
                    ),
                )
            return cur.rowcount == 1

    def withdraw_samples(
        self,
        segment_id: str,
        reading_ids: Iterable[str],
        reason: str = "field_false_alarm",
    ) -> tuple[int, str]:
        ids = [rid for rid in dict.fromkeys(reading_ids) if rid]
        with self._lock:
            policy = self.ensure_segment_policy(segment_id)
            row = self._conn.execute(
                "SELECT active_version, epoch_seq FROM segment_policies WHERE segment_id = ?",
                (segment_id,),
            ).fetchone()
            if not ids:
                return (0, policy.epoch_token)
            placeholders = ",".join("?" for _ in ids)
            now = _now_ms()
            with self._conn:
                cur = self._conn.execute(
                    f"""
                    UPDATE sample_audit_log
                    SET withdrawn = 1, withdrawn_reason = ?
                    WHERE segment_id = ? AND withdrawn = 0 AND reading_id IN ({placeholders})
                    """,
                    (reason, segment_id, *ids),
                )
                affected = cur.rowcount
                if affected == 0:
                    return (0, policy.epoch_token)
                next_seq = int(row["epoch_seq"]) + 1
                ver = int(row["active_version"])
                epoch_token = _make_epoch_token(segment_id, ver, next_seq, f"withdraw:{affected}:{reason}")
                self._conn.execute(
                    """
                    UPDATE segment_policies
                    SET epoch_seq = ?, epoch_token = ?, updated_at_ms = ?
                    WHERE segment_id = ?
                    """,
                    (next_seq, epoch_token, now, segment_id),
                )
                self._conn.execute(
                    """
                    INSERT INTO baseline_cache_epochs
                        (segment_id, epoch_token, policy_version, reason, invalidated_at_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (segment_id, epoch_token, ver, f"sample_withdrawal:{affected}:{reason}", now),
                )
            return (affected, epoch_token)

    def list_active_samples(
        self,
        segment_id: str,
        cutoff_event_ms: int | None = None,
        cutoff_arrival_ms: int | None = None,
        limit: int = 5000,
    ) -> list[AuditSampleRecord]:
        with self._lock:
            clauses = ["segment_id = ?", "withdrawn = 0"]
            params: list[object] = [segment_id]
            if cutoff_event_ms is not None:
                clauses.append("event_time_ms <= ?")
                params.append(cutoff_event_ms)
            if cutoff_arrival_ms is not None:
                clauses.append("arrival_time_ms <= ?")
                params.append(cutoff_arrival_ms)
            params.append(limit)
            rows = self._conn.execute(
                f"""
                SELECT reading_id, segment_id, district_id, event_time_ms, arrival_time_ms,
                       pressure_drop_kpa, flow_m3h, meter_state, withdrawn, withdrawn_reason, recorded_at_ms
                FROM sample_audit_log
                WHERE {' AND '.join(clauses)}
                ORDER BY event_time_ms ASC, arrival_time_ms ASC, reading_id ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [
                AuditSampleRecord(
                    reading_id=r["reading_id"],
                    segment_id=r["segment_id"],
                    district_id=r["district_id"],
                    event_time_ms=int(r["event_time_ms"]),
                    arrival_time_ms=int(r["arrival_time_ms"]),
                    pressure_drop_kpa=None if r["pressure_drop_kpa"] is None else float(r["pressure_drop_kpa"]),
                    flow_m3h=None if r["flow_m3h"] is None else float(r["flow_m3h"]),
                    meter_state=r["meter_state"],
                    withdrawn=bool(r["withdrawn"]),
                    withdrawn_reason=r["withdrawn_reason"],
                    recorded_at_ms=int(r["recorded_at_ms"]),
                )
                for r in rows
            ]

    def list_epoch_events(self, segment_id: str, limit: int = 50) -> list[EpochEventRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, segment_id, epoch_token, policy_version, reason, invalidated_at_ms
                FROM baseline_cache_epochs
                WHERE segment_id = ?
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (segment_id, limit),
            ).fetchall()
            return [
                EpochEventRecord(
                    event_id=int(r["event_id"]),
                    segment_id=r["segment_id"],
                    epoch_token=r["epoch_token"],
                    policy_version=int(r["policy_version"]),
                    reason=r["reason"],
                    invalidated_at_ms=int(r["invalidated_at_ms"]),
                )
                for r in rows
            ]

    def commit_dispatch_ticket(self, ticket: DispatchTicketRecord) -> tuple[DispatchTicketRecord, bool]:
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM dispatch_ledger WHERE idempotency_key = ?",
                (ticket.idempotency_key,),
            ).fetchone()
            if existing is not None:
                return (self._row_to_dispatch(existing), False)
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO dispatch_ledger
                        (idempotency_key, ticket_id, segment_id, policy_version, epoch_token,
                         severity, action_code, calibrated_prob, drift_index, ood_flag,
                         snapshot_json, created_at_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket.idempotency_key,
                        ticket.ticket_id,
                        ticket.segment_id,
                        ticket.policy_version,
                        ticket.epoch_token,
                        ticket.severity,
                        ticket.action_code,
                        ticket.calibrated_prob,
                        ticket.drift_index,
                        1 if ticket.ood_flag else 0,
                        ticket.snapshot_json,
                        ticket.created_at_ms,
                    ),
                )
            return (ticket, True)

    @staticmethod
    def _row_to_dispatch(row: sqlite3.Row) -> DispatchTicketRecord:
        return DispatchTicketRecord(
            idempotency_key=row["idempotency_key"],
            ticket_id=row["ticket_id"],
            segment_id=row["segment_id"],
            policy_version=int(row["policy_version"]),
            epoch_token=row["epoch_token"],
            severity=row["severity"],
            action_code=row["action_code"],
            calibrated_prob=float(row["calibrated_prob"]),
            drift_index=float(row["drift_index"]),
            ood_flag=bool(row["ood_flag"]),
            snapshot_json=row["snapshot_json"],
            created_at_ms=int(row["created_at_ms"]),
        )

    def list_dispatches(
        self,
        segment_id: str | None = None,
        limit: int = 100,
    ) -> list[DispatchTicketRecord]:
        with self._lock:
            if segment_id:
                rows = self._conn.execute(
                    """
                    SELECT * FROM dispatch_ledger
                    WHERE segment_id = ?
                    ORDER BY created_at_ms DESC, ticket_id DESC
                    LIMIT ?
                    """,
                    (segment_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM dispatch_ledger
                    ORDER BY created_at_ms DESC, ticket_id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [self._row_to_dispatch(r) for r in rows]
