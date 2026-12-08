from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from gas_grid_pressure.cli import main as cli_main
from gas_grid_pressure.http_api import create_http_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_exits_zero_and_returns_structured_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["demo", "--data-dir", tmp])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertEqual(out["command"], "demo")
            self.assertEqual(out["withdrawal"]["withdrawn_count"], 1)
            self.assertEqual(out["policy_transition"]["rolled_back_from"], 1)

    def test_cli_bench_measures_throughput_and_peak_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["bench", "--items", "120", "--data-dir", tmp])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertEqual(out["items_processed"], 120)
            self.assertGreater(out["throughput_items_per_sec"], 0.0)
            self.assertGreater(out["peak_memory_kib"], 0.0)

    def test_cli_fuzz_passes_all_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["fuzz", "--seed", "77", "--iterations", "15", "--data-dir", tmp])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertEqual(out["failures"], [])
            self.assertGreaterEqual(out["invariant_checks_passed"], 30)
            self.assertGreaterEqual(out["quarantined_sentinels"], 2)

    def test_http_healthz_and_routes_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_http_server(data_dir=Path(tmp), host="127.0.0.1", port=0)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                st, health = _http_json(f"http://127.0.0.1:{port}/healthz")
                self.assertEqual(st, 200)
                self.assertTrue(health["ok"])
                self.assertEqual(health["wal_mode"], "wal")

                st_r, routes = _http_json(f"http://127.0.0.1:{port}/routes")
                self.assertEqual(st_r, 200)
                self.assertTrue(routes["ok"])
                paths = {r["path"] for r in routes["routes"]}
                self.assertIn("/api/v1/ingest", paths)
                self.assertIn("/api/v1/dispatches", paths)
            finally:
                srv.shutdown()
                srv.server_close()
                srv.coordinator.close()
                thread.join(timeout=2)

    def test_http_ingest_policy_version_rollback_and_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_http_server(data_dir=Path(tmp), host="127.0.0.1", port=0)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                readings = [
                    {
                        "reading_id": f"http-r-{i}",
                        "meter_id": "HM-1",
                        "district_id": "west-old",
                        "event_time_ms": 1_733_600_000_000 + i * 60_000,
                        "arrival_time_ms": 1_733_600_000_000 + i * 60_000 + 500,
                        "inlet_pressure": (28.2 + 0.05 * i) / 100.0,
                        "outlet_pressure": 25.0 / 100.0,
                        "pressure_unit": "bar",
                        "flow_value": 110.0,
                        "flow_unit": "m3/h",
                    }
                    for i in range(8)
                ]
                st, ingest_res = _http_json(
                    f"{base}/api/v1/ingest",
                    method="POST",
                    payload={"segment_id": "SEG-HTTP-01", "readings": readings, "request_key": "req-1"},
                )
                self.assertEqual(st, 200)
                self.assertTrue(ingest_res["ok"])
                self.assertEqual(ingest_res["policy_version"], 1)

                st_g, pol_res = _http_json(f"{base}/api/v1/policies/SEG-HTTP-01")
                self.assertEqual(st_g, 200)
                self.assertEqual(pol_res["policy"]["active_version"], 1)

                st_u, upd_res = _http_json(
                    f"{base}/api/v1/policies/SEG-HTTP-01",
                    method="POST",
                    payload={
                        "expected_version": 1,
                        "change_note": "summer_shift",
                        "params": {"season_tag": "summer_valley", "nominal_pressure_kpa": 2.4},
                    },
                )
                self.assertEqual(st_u, 200)
                self.assertEqual(upd_res["policy"]["active_version"], 2)

                # Optimistic lock conflict must return 409.
                st_c, conflict = _http_json(
                    f"{base}/api/v1/policies/SEG-HTTP-01",
                    method="POST",
                    payload={
                        "expected_version": 1,
                        "change_note": "stale_update",
                        "params": {"season_tag": "conflict"},
                    },
                )
                self.assertEqual(st_c, 409)
                self.assertFalse(conflict["ok"])

                # Rollback to v1 succeeds and produces v3.
                st_rb, rb_res = _http_json(
                    f"{base}/api/v1/policies/SEG-HTTP-01/rollback",
                    method="POST",
                    payload={"expected_version": 2, "target_version": 1, "reason": "revert"},
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(rb_res["policy"]["active_version"], 3)
                self.assertEqual(rb_res["policy"]["rolled_back_from"], 1)
            finally:
                srv.shutdown()
                srv.server_close()
                srv.coordinator.close()
                thread.join(timeout=2)

    def test_http_sample_withdrawal_and_dispatch_ledger_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_http_server(data_dir=Path(tmp), host="127.0.0.1", port=0)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                readings = [
                    {
                        "reading_id": f"wd-{i}",
                        "meter_id": "WM-1",
                        "district_id": "south",
                        "event_time_ms": 1_733_650_000_000 + i * 60_000,
                        "inlet_pressure": 28.2 if i < 6 else 31.5,
                        "outlet_pressure": 25.0,
                        "pressure_unit": "kPa",
                        "flow_value": 100.0,
                    }
                    for i in range(7)
                ]
                st, _ = _http_json(
                    f"{base}/api/v1/ingest",
                    method="POST",
                    payload={"segment_id": "SEG-HTTP-02", "readings": readings, "request_key": "wd-req"},
                )
                self.assertEqual(st, 200)

                st_w, wd_res = _http_json(
                    f"{base}/api/v1/samples/withdraw",
                    method="POST",
                    payload={"segment_id": "SEG-HTTP-02", "reading_ids": ["wd-6"], "reason": "benign_test"},
                )
                self.assertEqual(st_w, 200)
                self.assertEqual(wd_res["withdrawn_count"], 1)
                self.assertEqual(wd_res["remaining_observed"], 6)

                st_d, disp = _http_json(f"{base}/api/v1/dispatches?segment_id=SEG-HTTP-02")
                self.assertEqual(st_d, 200)
                self.assertGreaterEqual(disp["count"], 2)
            finally:
                srv.shutdown()
                srv.server_close()
                srv.coordinator.close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
