#!/usr/bin/env python3
"""Reproducible PerfLens Benchmark Suite over `sammshen/lmcache-agentic-traces`.

Verifies Shard 0 via DuckDB/PyArrow when available, runs multi-replica
KV-cache scheduling experiments across Round-Robin, Least-Loaded, and
Radix-Tree Prefix-Affinity + LRU, and profiles Hardware Rooflines across
NVIDIA H200 SXM, Google TPU v5p, and AWS Trainium2.

Run with:
    uv run --with duckdb --with pyarrow python3 benchmarks/run_benchmarks.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perflens.roofline import analyze_roofline, list_accelerators
from perflens.scheduler import simulate_scheduler
from perflens.traces import load_seed_bundle, load_trace_turns

OUT_PATH = ROOT / "benchmarks" / "latest_results.json"
LAMBDA_SNAPSHOT_PATH = ROOT / "perflens" / "data" / "benchmark_snapshot.json"
PARQUET_PATH = ROOT / "data" / "hf_parquet" / "0000.parquet"


def _verify_parquet_duckdb() -> Dict[str, Any]:
    if not PARQUET_PATH.exists():
        return {"parquet_verified": False, "note": "Using committed HF seed bundle"}
    try:
        import duckdb

        con = duckdb.connect()
        rows, sessions = con.execute(
            f"SELECT count(*), count(DISTINCT session_id) FROM read_parquet('{PARQUET_PATH}')"
        ).fetchone()
        return {
            "parquet_verified": True,
            "parquet_rows": int(rows),
            "parquet_sessions": int(sessions),
            "parquet_bytes": PARQUET_PATH.stat().st_size,
        }
    except Exception as exc:
        return {"parquet_verified": False, "error": str(exc)}


def main() -> None:
    t_start = time.perf_counter()
    bundle = load_seed_bundle()
    turns = load_trace_turns()
    duckdb_check = _verify_parquet_duckdb()

    scenarios = [
        {
            "id": "h200_4x_64gb",
            "label": "4x NVIDIA H200 SXM · 64 GB KV/replica · 1.0x context",
            "num_replicas": 4,
            "kv_cache_gb": 64.0,
            "context_scale": 1.0,
            "accelerator": "h200",
        },
        {
            "id": "h200_4x_24gb_pressure",
            "label": "4x NVIDIA H200 SXM · 24 GB KV/replica (HBM Pressure)",
            "num_replicas": 4,
            "kv_cache_gb": 24.0,
            "context_scale": 1.0,
            "accelerator": "h200",
        },
        {
            "id": "h200_8x_64gb_130k",
            "label": "8x NVIDIA H200 SXM · 64 GB KV/replica · 1.75x (up to 133K ctx)",
            "num_replicas": 8,
            "kv_cache_gb": 64.0,
            "context_scale": 1.75,
            "accelerator": "h200",
        },
        {
            "id": "tpu_v5p_8x_48gb",
            "label": "8x Google TPU v5p (v5p-8 slice) · 48 GB KV/replica · 1.0x context",
            "num_replicas": 8,
            "kv_cache_gb": 48.0,
            "context_scale": 1.0,
            "accelerator": "tpu_v5p",
        },
        {
            "id": "trainium2_6x_48gb",
            "label": "6x AWS Trainium2 (iso-FLOPs) · 48 GB KV/replica · 1.0x context",
            "num_replicas": 6,
            "kv_cache_gb": 48.0,
            "context_scale": 1.0,
            "accelerator": "trainium2",
        },
    ]

    scheduler_benchmarks: List[Dict[str, Any]] = []
    primary_sim: Dict[str, Any] = {}
    for sc in scenarios:
        ts = time.perf_counter()
        res = simulate_scheduler(
            num_replicas=sc["num_replicas"],
            kv_cache_gb=sc["kv_cache_gb"],
            policy="prefix_affinity",
            context_scale=sc["context_scale"],
            accelerator=sc["accelerator"],
            turns=turns,
            compare_all=True,
        )
        elapsed_ms = round((time.perf_counter() - ts) * 1000.0, 1)
        entry = {
            **sc,
            "runtime_ms": elapsed_ms,
            "comparisons": res["comparisons"],
            "speedup_vs_round_robin": res["speedup_vs_round_robin"],
        }
        scheduler_benchmarks.append(entry)
        if sc["id"] == "h200_4x_64gb":
            primary_sim = res
        pa = res["comparisons"]["prefix_affinity"]
        rr = res["comparisons"]["round_robin"]
        print(
            f"[{sc['id']}] hit: RR={rr['prefix_hit_rate_pct']:.1f}% -> PA={pa['prefix_hit_rate_pct']:.1f}% | "
            f"p95 TTFT: {rr['ttft_p95_ms']:.0f}ms -> {pa['ttft_p95_ms']:.0f}ms "
            f"({res['speedup_vs_round_robin']['ttft_p95_reduction_x']}x) | {elapsed_ms}ms"
        )

    # Hardware Roofline matrix at 32K context, batch 16, 95.9% KV hit (measured PA hit rate)
    pa_hit_rate = primary_sim["comparisons"]["prefix_affinity"]["prefix_hit_rate_pct"] / 100.0
    roofline_matrix = {
        acc["id"]: analyze_roofline(
            accelerator=acc["id"],
            batch_size=16,
            seq_len=32768,
            kv_hit_rate=pa_hit_rate,
            output_tokens=105,
            pre_gap_ms=705.0,
            queue_ms=primary_sim["comparisons"]["prefix_affinity"]["avg_queue_ms"],
        )
        for acc in list_accelerators()
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_benchmark_runtime_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        "dataset": {
            "name": bundle["dataset"],
            "dataset_total_turns": bundle["dataset_total_turns"],
            "shard_file": bundle["shard_file"],
            "shard_stats": bundle["shard_stats"],
            "duckdb_verification": duckdb_check,
        },
        "accelerators": list_accelerators(),
        "scheduler_benchmarks": scheduler_benchmarks,
        "primary_scenario_detail": {
            "config": primary_sim["config"],
            "per_replica": primary_sim["selected"]["per_replica"],
            "stragglers": primary_sim["selected"]["stragglers"][:8],
            "timeline": primary_sim["selected"]["timeline"],
        },
        "roofline_matrix": roofline_matrix,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Compact snapshot inside perflens/data/ so Lambda /api/overview is instant (<5ms)
    LAMBDA_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LAMBDA_SNAPSHOT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    print(f"[OK] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
    print(f"[OK] Wrote {LAMBDA_SNAPSHOT_PATH} ({LAMBDA_SNAPSHOT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
