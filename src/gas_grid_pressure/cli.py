from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from gas_grid_pressure.coordinator import GasGridCoordinator, resolve_default_data_dir
from gas_grid_pressure.grid_baseline_sqlite.contracts import PolicyParams
from gas_grid_pressure.http_api import create_http_server
from gas_grid_pressure.leak_prob_calibrator.service import stable_log_sum_exp, stable_sigmoid
from gas_grid_pressure.meter_telemetry_intake.contracts import (
    MeterObservationState,
    RawMeterFrame,
)
from gas_grid_pressure.pressure_drift_watch.contracts import DriftLevel
from gas_grid_pressure.pressure_online_stats.service import PressureOnlineStatsService


def _run_demo(data_dir: Path) -> dict[str, Any]:
    coord = GasGridCoordinator(data_dir=data_dir)
    try:
        seg = "SEG-NORTH-04"
        base_ts = 1_733_600_000_000
        frames: list[RawMeterFrame] = []
        units = ["kPa", "bar", "psi", "mbar"]
        for i in range(28):
            drop_kpa = 3.15 + 0.08 * math.sin(i * 0.4) + (0.04 if i >= 20 else 0.0)
            unit = units[i % len(units)]
            if unit == "bar":
                inlet, outlet = (25.0 + drop_kpa) / 100.0, 25.0 / 100.0
            elif unit == "psi":
                inlet, outlet = (25.0 + drop_kpa) / 6.894757293168, 25.0 / 6.894757293168
            elif unit == "mbar":
                inlet, outlet = (25.0 + drop_kpa) * 10.0, 25.0 * 10.0
            else:
                inlet, outlet = 25.0 + drop_kpa, 25.0
            frames.append(
                RawMeterFrame(
                    reading_id=f"demo-{i:03d}",
                    segment_id=seg,
                    meter_id=f"MTR-{(i % 3) + 1}",
                    district_id="old-cast-iron" if i % 4 == 0 else "new-pe-grid",
                    event_time_ms=base_ts + i * 60_000,
                    arrival_time_ms=base_ts + i * 60_000 + (180_000 if i == 5 else 2_000),
                    inlet_pressure=inlet,
                    outlet_pressure=outlet,
                    pressure_unit=unit,
                    flow_value=120.0 + 15.0 * math.cos(i * 0.3),
                    flow_unit="m3/h",
                    pipe_age_years=32 if i % 4 == 0 else 8,
                    reporting_propensity=0.22 if i % 4 == 0 else 0.92,
                )
            )
        # Inject one maintenance gap, one sentinel fault, and one false-alarm spike.
        frames.append(
            RawMeterFrame(
                reading_id="demo-gap-01",
                segment_id=seg,
                meter_id="MTR-2",
                district_id="new-pe-grid",
                event_time_ms=base_ts + 28 * 60_000,
                arrival_time_ms=base_ts + 28 * 60_000 + 1_000,
                inlet_pressure=None,
                outlet_pressure=None,
                pressure_unit="kPa",
                flow_value=118.0,
                maintenance_flag=True,
            )
        )
        frames.append(
            RawMeterFrame(
                reading_id="demo-sentinel-01",
                segment_id=seg,
                meter_id="MTR-3",
                district_id="old-cast-iron",
                event_time_ms=base_ts + 29 * 60_000,
                arrival_time_ms=base_ts + 29 * 60_000 + 1_000,
                inlet_pressure=65535.0,
                outlet_pressure=25.0,
                pressure_unit="kPa",
                flow_value=125.0,
            )
        )
        frames.append(
            RawMeterFrame(
                reading_id="demo-false-alarm-01",
                segment_id=seg,
                meter_id="MTR-1",
                district_id="old-cast-iron",
                event_time_ms=base_ts + 30 * 60_000,
                arrival_time_ms=base_ts + 30 * 60_000 + 1_000,
                inlet_pressure=30.4,
                outlet_pressure=25.0,
                pressure_unit="kPa",
                flow_value=95.0,
                pipe_age_years=34,
                reporting_propensity=0.20,
            )
        )

        initial_run = coord.process_batch(seg, frames, request_key="demo-initial")
        v1 = initial_run["policy_version"]
        ep1 = initial_run["epoch_token"]

        summer_policy = coord.update_policy(
            seg,
            expected_version=v1,
            new_params=PolicyParams(
                season_tag="summer_valley",
                nominal_pressure_kpa=2.4,
                pressure_span_kpa=0.35,
                leak_logit_scale=1.10,
                leak_logit_shift=-1.45,
            ),
            change_note="seasonal_regulator_shift",
        )
        rolled_back = coord.rollback_policy(
            seg,
            expected_version=summer_policy.active_version,
            target_version=v1,
            reason="cold_snap_reversion",
        )
        withdrawal = coord.withdraw_false_alarm_samples(
            seg,
            ["demo-false-alarm-01"],
            reason="valve_test_confirmed_benign",
        )

        return {
            "ok": True,
            "command": "demo",
            "segment_id": seg,
            "initial_intake": initial_run["intake"],
            "initial_dispatch": initial_run["dispatch"],
            "policy_transition": {
                "initial_version": v1,
                "initial_epoch": ep1,
                "summer_version": summer_policy.active_version,
                "summer_epoch": summer_policy.epoch_token,
                "rolled_back_version": rolled_back.active_version,
                "rolled_back_from": rolled_back.rolled_back_from,
                "rolled_back_epoch": rolled_back.epoch_token,
            },
            "withdrawal": {
                "withdrawn_count": withdrawal["withdrawn_count"],
                "new_epoch": withdrawal["epoch_token"],
                "remaining_observed": withdrawal["remaining_observed"],
                "rebuilt_mean_kpa": round(withdrawal["rebuilt_stats"]["mean"], 6),
                "re_adjudication_action": (
                    None
                    if withdrawal["re_adjudication"] is None
                    else withdrawal["re_adjudication"]["action"]
                ),
            },
        }
    finally:
        coord.close()


def _run_bench(data_dir: Path, items: int) -> dict[str, Any]:
    count = max(20, items)
    rng = random.Random(2026)
    coord = GasGridCoordinator(data_dir=data_dir)
    try:
        segments = ["SEG-B01", "SEG-B02", "SEG-B03"]
        for seg in segments:
            coord.ensure_policy(seg)

        tracemalloc.start()
        t_start = time.perf_counter()
        latencies_ms: list[float] = []
        base_ts = 1_733_700_000_000
        batch_size = 20

        processed = 0
        for batch_idx in range(0, count, batch_size):
            seg = segments[(batch_idx // batch_size) % len(segments)]
            chunk_n = min(batch_size, count - batch_idx)
            frames = [
                RawMeterFrame(
                    reading_id=f"bench-{batch_idx + j}",
                    segment_id=seg,
                    meter_id=f"BM-{j % 4}",
                    district_id="d-north" if j % 3 else "d-old",
                    event_time_ms=base_ts + (batch_idx + j) * 30_000,
                    arrival_time_ms=base_ts + (batch_idx + j) * 30_000 + 500,
                    inlet_pressure=28.2 + rng.gauss(0.0, 0.25),
                    outlet_pressure=25.0,
                    pressure_unit="kPa",
                    flow_value=110.0 + rng.gauss(0.0, 8.0),
                    flow_unit="m3/h",
                    reporting_propensity=0.35 if j % 3 == 0 else 0.95,
                )
                for j in range(chunk_n)
            ]
            t0 = time.perf_counter()
            coord.process_batch(seg, frames, commit_dispatch=(batch_idx % 40 == 0))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms / chunk_n)
            processed += chunk_n

        total_sec = max(1e-9, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        return {
            "ok": True,
            "command": "bench",
            "items_processed": processed,
            "elapsed_ms": round(total_sec * 1000.0, 3),
            "throughput_items_per_sec": round(processed / total_sec, 2),
            "p95_item_latency_ms": round(latencies_ms[p95_idx], 4),
            "peak_memory_kib": round(peak_bytes / 1024.0, 2),
        }
    finally:
        coord.close()


def _run_fuzz(data_dir: Path, seed: int, iterations: int) -> dict[str, Any]:
    rng = random.Random(seed)
    iters = max(5, iterations)
    failures: list[str] = []
    quarantined_sentinels = 0
    missing_frames = 0
    checks_passed = 0

    stats_svc = PressureOnlineStatsService()
    for it in range(iters):
        # 1. Arbitrary chunk-split & permutation equivalence on high-offset signals.
        n = rng.randint(12, 40)
        offset = 1e8 if it % 2 == 0 else 3.2
        vals = [offset + rng.uniform(-0.8, 0.8) for _ in range(n)]
        seq_snap = stats_svc.ingest_values(f"seq-{it}", vals)

        shuffled = list(vals)
        rng.shuffle(shuffled)
        cut1 = rng.randint(1, n - 2)
        cut2 = rng.randint(cut1 + 1, n - 1)
        parts = [
            stats_svc.build_partition(shuffled[:cut1]),
            stats_svc.build_partition(shuffled[cut1:cut2]),
            stats_svc.build_partition(shuffled[cut2:]),
        ]
        merged_snap = stats_svc.merge_partitions_into_segment(f"mrg-{it}", parts)
        if abs(seq_snap.mean - merged_snap.mean) > 1e-5 or abs(seq_snap.population_variance - merged_snap.population_variance) > 1e-6:
            failures.append(f"iter {it}: chunk/order variance drift")
        else:
            checks_passed += 1

        # 2. Extreme logit overflow/underflow stability.
        extreme = rng.choice([-10000.0, -750.0, 0.0, 750.0, 10000.0])
        p = stable_sigmoid(extreme)
        lse = stable_log_sum_exp([extreme, -extreme, 0.0])
        if not (0.0 <= p <= 1.0 and math.isfinite(p) and math.isfinite(lse)):
            failures.append(f"iter {it}: non-finite probability/lse for {extreme}")
        else:
            checks_passed += 1

    # 3. End-to-end adversarial frames: unit mix, sentinels, constant signals, degenerate windows.
    coord = GasGridCoordinator(data_dir=data_dir)
    try:
        seg = "SEG-FUZZ-01"
        base_ts = 1_733_800_000_000
        frames = [
            RawMeterFrame(
                reading_id=f"fz-obs-{i}",
                segment_id=seg,
                meter_id="FM-1",
                district_id="d-fuzz",
                event_time_ms=base_ts + i * 60_000,
                arrival_time_ms=base_ts + i * 60_000 + rng.randint(0, 5_000),
                inlet_pressure=28.0 / 100.0,
                outlet_pressure=25.0 / 100.0,
                pressure_unit="bar",
                flow_value=100.0,
            )
            for i in range(14)
        ]
        frames.extend(
            [
                RawMeterFrame(
                    reading_id="fz-sent-1",
                    segment_id=seg,
                    meter_id="FM-2",
                    district_id="d-fuzz",
                    event_time_ms=base_ts + 900_000,
                    arrival_time_ms=base_ts + 901_000,
                    inlet_pressure=-999.0,
                    outlet_pressure=25.0,
                    pressure_unit="kPa",
                ),
                RawMeterFrame(
                    reading_id="fz-sent-2",
                    segment_id=seg,
                    meter_id="FM-2",
                    district_id="d-fuzz",
                    event_time_ms=base_ts + 960_000,
                    arrival_time_ms=base_ts + 961_000,
                    inlet_pressure="NaN",
                    outlet_pressure=25.0,
                    pressure_unit="kPa",
                ),
                RawMeterFrame(
                    reading_id="fz-miss-1",
                    segment_id=seg,
                    meter_id="FM-2",
                    district_id="d-fuzz",
                    event_time_ms=base_ts + 1_020_000,
                    arrival_time_ms=base_ts + 1_021_000,
                    inlet_pressure=None,
                    outlet_pressure=None,
                    pressure_unit="kPa",
                ),
            ]
        )
        res = coord.process_batch(seg, frames)
        quarantined_sentinels += int(res["intake"]["sentinel"])
        missing_frames += int(res["intake"]["missing"])
        if res["drift"]["level"] not in {DriftLevel.CONSTANT_SIGNAL.value, DriftLevel.STABLE.value, DriftLevel.INSUFFICIENT_DATA.value}:
            failures.append(f"unexpected constant-channel drift level: {res['drift']['level']}")
        else:
            checks_passed += 1

        # Verify unit conversion invariance across kPa vs psi.
        kpa_rep = coord.intake.ingest_batch(
            [
                RawMeterFrame(
                    reading_id="unit-kpa",
                    segment_id="SEG-UNIT",
                    meter_id="UM-1",
                    district_id="d-u",
                    event_time_ms=base_ts,
                    arrival_time_ms=base_ts,
                    inlet_pressure=28.5,
                    outlet_pressure=25.0,
                    pressure_unit="kPa",
                ),
                RawMeterFrame(
                    reading_id="unit-psi",
                    segment_id="SEG-UNIT",
                    meter_id="UM-2",
                    district_id="d-u",
                    event_time_ms=base_ts + 1000,
                    arrival_time_ms=base_ts + 1000,
                    inlet_pressure=28.5 / 6.894757293168,
                    outlet_pressure=25.0 / 6.894757293168,
                    pressure_unit="psi",
                ),
            ]
        )
        obs_unit = [r for r in kpa_rep.ordered_readings if r.meter_state == MeterObservationState.OBSERVED]
        if len(obs_unit) == 2 and obs_unit[0].pressure_drop_kpa is not None and obs_unit[1].pressure_drop_kpa is not None:
            if abs(obs_unit[0].pressure_drop_kpa - obs_unit[1].pressure_drop_kpa) < 1e-9:
                checks_passed += 1
            else:
                failures.append("kPa vs psi unit conversion mismatch")
        else:
            failures.append("unit check failed to accept both frames")
    finally:
        coord.close()

    return {
        "ok": len(failures) == 0,
        "command": "fuzz",
        "seed": seed,
        "iterations": iters,
        "invariant_checks_passed": checks_passed,
        "quarantined_sentinels": quarantined_sentinels,
        "missing_frames": missing_frames,
        "failures": failures,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gas_grid_pressure",
        description="Municipal gas pressure-drop online baseline, unit normalization, drift, and dispatch CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end municipal gas pressure monitoring demonstration")
    p_demo.add_argument("--data-dir", default=None, help="Directory for runtime SQLite state")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=600, help="Number of telemetry frames to process")
    p_bench.add_argument("--data-dir", default=None, help="Directory for runtime SQLite state")

    p_fuzz = sub.add_parser("fuzz", help="Run randomized equivalence, extreme-value, and fault-isolation checks")
    p_fuzz.add_argument("--seed", type=int, default=42, help="PRNG seed")
    p_fuzz.add_argument("--iterations", type=int, default=40, help="Number of randomized verification rounds")
    p_fuzz.add_argument("--data-dir", default=None, help="Directory for runtime SQLite state")

    p_serve = sub.add_parser("serve", help="Start the standard-library HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--data-dir", default=None, help="Directory for runtime SQLite state")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        data_dir = Path(args.data_dir) if args.data_dir else resolve_default_data_dir()
        server = create_http_server(data_dir=data_dir, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.coordinator.close()
        return 0

    if args.data_dir:
        base_dir = Path(args.data_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        default_parent = resolve_default_data_dir()
        default_parent.mkdir(parents=True, exist_ok=True)
        temp_ctx = tempfile.TemporaryDirectory(prefix=f"{args.command}-", dir=str(default_parent))
        base_dir = Path(temp_ctx.name)

    try:
        if args.command == "demo":
            result = _run_demo(base_dir)
        elif args.command == "bench":
            result = _run_bench(base_dir, items=args.items)
        elif args.command == "fuzz":
            result = _run_fuzz(base_dir, seed=args.seed, iterations=args.iterations)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok") else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
