from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gas_grid_pressure.coordinator import GasGridCoordinator
from gas_grid_pressure.dispatch_risk_arbiter.contracts import VersionMismatchError
from gas_grid_pressure.grid_baseline_sqlite.contracts import (
    OptimisticLockError,
    PolicyNotFoundError,
    PolicyParams,
    VersionNotFoundError,
)
from gas_grid_pressure.meter_telemetry_intake.contracts import (
    RawMeterFrame,
    TelemetryIntakeError,
)

MAX_BODY_BYTES = 2 * 1024 * 1024

ROUTE_CATALOG = [
    {"method": "GET", "path": "/healthz", "description": "Service and SQLite WAL health check"},
    {"method": "GET", "path": "/routes", "description": "List all available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/ingest", "description": "Ingest telemetry frames and run baseline/dispatch"},
    {"method": "GET", "path": "/api/v1/policies/<segment_id>", "description": "Fetch active segment policy and history"},
    {"method": "POST", "path": "/api/v1/policies/<segment_id>", "description": "Optimistic-locked segment policy update"},
    {
        "method": "POST",
        "path": "/api/v1/policies/<segment_id>/rollback",
        "description": "Rollback segment policy to an earlier version and bump cache epoch",
    },
    {"method": "POST", "path": "/api/v1/samples/withdraw", "description": "Withdraw false-alarm samples and rebuild state"},
    {"method": "GET", "path": "/api/v1/dispatches", "description": "List idempotent patrol dispatch tickets"},
]


def _frame_from_payload(segment_id: str, idx: int, item: dict[str, Any]) -> RawMeterFrame:
    return RawMeterFrame(
        reading_id=str(item.get("reading_id") or f"{segment_id}-r-{idx}"),
        segment_id=str(item.get("segment_id") or segment_id),
        meter_id=str(item.get("meter_id") or f"MTR-{segment_id}"),
        district_id=str(item.get("district_id") or "district-central"),
        event_time_ms=int(item["event_time_ms"]),
        arrival_time_ms=int(item.get("arrival_time_ms", item["event_time_ms"])),
        inlet_pressure=item.get("inlet_pressure"),
        outlet_pressure=item.get("outlet_pressure"),
        pressure_unit=str(item.get("pressure_unit", "kPa")),
        flow_value=item.get("flow_value"),
        flow_unit=str(item.get("flow_unit", "m3/h")),
        pipe_age_years=int(item.get("pipe_age_years", 15)),
        reporting_propensity=float(item.get("reporting_propensity", 1.0)),
        pressure_drop_direct=item.get("pressure_drop_direct"),
        maintenance_flag=bool(item.get("maintenance_flag", False)),
    )


class GasGridHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], coordinator: GasGridCoordinator) -> None:
        self.coordinator = coordinator
        super().__init__(server_address, GasGridRequestHandler)


class GasGridRequestHandler(BaseHTTPRequestHandler):
    server: GasGridHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = int(self.headers.get("Content-Length", "0") or "0")
        if raw_len <= 0:
            return {}
        if raw_len > MAX_BODY_BYTES:
            raise ValueError("Request payload exceeds maximum allowed size")
        data = self.rfile.read(raw_len)
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.server.coordinator.health_snapshot())
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"ok": True, "routes": ROUTE_CATALOG})
                return

            if path == "/api/v1/dispatches":
                seg = query.get("segment_id", [None])[0]
                limit = max(1, min(500, int(query.get("limit", ["50"])[0])))
                items = self.server.coordinator.arbiter.list_recent_dispatches(segment_id=seg, limit=limit)
                self._send_json(HTTPStatus.OK, {"ok": True, "count": len(items), "items": items})
                return

            if path.startswith("/api/v1/policies/"):
                segment_id = urllib.parse.unquote(path[len("/api/v1/policies/"):])
                if not segment_id or "/" in segment_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid segment_id"})
                    return
                summary = self.server.coordinator.get_policy_summary(segment_id)
                self._send_json(HTTPStatus.OK, {"ok": True, **summary})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except PolicyNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"

        try:
            body = self._read_json_body()

            if path == "/api/v1/ingest":
                segment_id = str(body.get("segment_id", "")).strip()
                raw_list = body.get("readings")
                if not segment_id or not isinstance(raw_list, list) or not raw_list:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "segment_id and non-empty readings list are required"},
                    )
                    return
                frames = [_frame_from_payload(segment_id, i, row) for i, row in enumerate(raw_list)]
                result = self.server.coordinator.process_batch(
                    segment_id,
                    frames,
                    commit_dispatch=bool(body.get("commit_dispatch", True)),
                    request_key=body.get("request_key"),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **result})
                return

            if path == "/api/v1/samples/withdraw":
                segment_id = str(body.get("segment_id", "")).strip()
                reading_ids = body.get("reading_ids")
                if not segment_id or not isinstance(reading_ids, list):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": "segment_id and reading_ids list are required"},
                    )
                    return
                result = self.server.coordinator.withdraw_false_alarm_samples(
                    segment_id,
                    [str(x) for x in reading_ids],
                    reason=str(body.get("reason", "field_false_alarm")),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **result})
                return

            if path.startswith("/api/v1/policies/") and path.endswith("/rollback"):
                inner = path[len("/api/v1/policies/"): -len("/rollback")]
                segment_id = urllib.parse.unquote(inner.strip("/"))
                if not segment_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "segment_id is required"})
                    return
                expected_v = int(body["expected_version"])
                target_v = int(body["target_version"])
                reason = str(body.get("reason", "api_rollback"))
                actor = str(body.get("actor", "api"))
                restored = self.server.coordinator.rollback_policy(
                    segment_id,
                    expected_version=expected_v,
                    target_version=target_v,
                    reason=reason,
                    actor=actor,
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "policy": restored.to_dict()})
                return

            if path.startswith("/api/v1/policies/"):
                segment_id = urllib.parse.unquote(path[len("/api/v1/policies/"):])
                if not segment_id or "/" in segment_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid segment_id"})
                    return
                params_payload = body.get("params")
                if not isinstance(params_payload, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "params object is required"})
                    return
                new_params = PolicyParams.from_dict(params_payload)
                if "expected_version" not in body:
                    created = self.server.coordinator.ensure_policy(segment_id, new_params)
                    self._send_json(HTTPStatus.OK, {"ok": True, "policy": created.to_dict()})
                    return
                updated = self.server.coordinator.update_policy(
                    segment_id,
                    expected_version=int(body["expected_version"]),
                    new_params=new_params,
                    change_note=str(body.get("change_note", "api_update")),
                    actor=str(body.get("actor", "api")),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "policy": updated.to_dict()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except (OptimisticLockError, VersionMismatchError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
        except (PolicyNotFoundError, VersionNotFoundError) as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        except (KeyError, ValueError, json.JSONDecodeError, TelemetryIntakeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def create_http_server(
    data_dir: str | Path | None = None,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> GasGridHTTPServer:
    coordinator = GasGridCoordinator(data_dir=data_dir)
    return GasGridHTTPServer((host, port), coordinator)
