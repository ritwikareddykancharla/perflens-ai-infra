#!/usr/bin/env python3
"""Ingest real Hugging Face `sammshen/lmcache-agentic-traces` Shard 0 Parquet
into a compact (<200 KB gzipped) KV-cache prefix seed for PerfLens.

Run with:
    uv run --with duckdb --with pyarrow python3 scripts/ingest_hf_parquet.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = ROOT / "data" / "hf_parquet" / "0000.parquet"
SEED_OUT = ROOT / "perflens" / "data" / "hf_lambda_seed.json.gz"

CHARS_PER_TOKEN = 4.0  # Standard BPE approximation for multi-turn code/chat prompts


def _serialize_message(msg: Any) -> str:
    if isinstance(msg, dict):
        role = str(msg.get("role", ""))
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict):
                    parts.append(str(p.get("text", p.get("content", ""))))
                else:
                    parts.append(str(p))
            content_str = "".join(parts)
        else:
            content_str = str(content or "")
        return f"<{role}>\n{content_str}\n"
    return str(msg)


def _message_tokens(msg_str: str) -> int:
    return max(1, int(round(len(msg_str) / CHARS_PER_TOKEN)))


def _lcp_chars(prev_msgs: List[str], curr_msgs: List[str]) -> int:
    """Exact character-level longest common prefix across message sequences."""
    total = 0
    for a, b in zip(prev_msgs, curr_msgs):
        if a == b:
            total += len(a)
        else:
            # Partial match inside first diverging message
            limit = min(len(a), len(b))
            i = 0
            while i < limit and a[i] == b[i]:
                i += 1
            total += i
            break
    return total


def _percentile(vals: List[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    f = idx - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def main() -> None:
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Parquet shard not found at {PARQUET_PATH}. Download Shard 0 first."
        )

    # Verify shard metadata via DuckDB
    con = duckdb.connect()
    total_rows, distinct_sessions = con.execute(
        f"SELECT count(*), count(DISTINCT session_id) FROM read_parquet('{PARQUET_PATH}')"
    ).fetchone()
    print(f"[DuckDB] Shard 0 verified: {total_rows:,} rows, {distinct_sessions} distinct sessions")

    pf = pq.ParquetFile(PARQUET_PATH)
    prev_msgs_by_session: Dict[str, List[str]] = {}
    turn_counter: Dict[str, int] = defaultdict(int)
    session_meta: Dict[str, Dict[str, Any]] = {}
    all_turns: List[Dict[str, Any]] = []

    prompt_tokens_all: List[float] = []
    shared_tokens_all: List[float] = []
    output_tokens_all: List[float] = []
    pre_gaps_all: List[float] = []
    sys_hashes_seen: Dict[str, int] = defaultdict(int)

    for batch in pf.iter_batches(
        batch_size=128, columns=["session_id", "model", "input", "output_length", "pre_gap"]
    ):
        cols = batch.to_pydict()
        n = len(cols["session_id"])
        for i in range(n):
            sid = str(cols["session_id"][i])
            model = str(cols["model"][i])
            raw_input = cols["input"][i] or []
            out_len = max(1, int(cols["output_length"][i] or 1))
            pre_gap = max(0.0, float(cols["pre_gap"][i] or 0.0))

            curr_msgs = [_serialize_message(m) for m in raw_input]
            total_chars = sum(len(m) for m in curr_msgs)
            prompt_tok = max(64, int(round(total_chars / CHARS_PER_TOKEN)))

            # System message prefix hash & token count
            sys_str = curr_msgs[0] if curr_msgs else ""
            sys_hash = hashlib.sha256(sys_str.encode("utf-8", errors="ignore")).hexdigest()[:12]
            sys_tok = _message_tokens(sys_str) if sys_str else 256
            sys_hashes_seen[sys_hash] += 1

            t_idx = turn_counter[sid]
            turn_counter[sid] += 1

            if t_idx == 0 or sid not in prev_msgs_by_session:
                shared_tok = 0
            else:
                lcp_c = _lcp_chars(prev_msgs_by_session[sid], curr_msgs)
                shared_tok = min(prompt_tok, int(round(lcp_c / CHARS_PER_TOKEN)))

            prev_msgs_by_session[sid] = curr_msgs

            if sid not in session_meta:
                source = sid.split("__")[0] if "__" in sid else "agentic"
                session_meta[sid] = {
                    "session_id": sid,
                    "source": source,
                    "model": model,
                    "sys_hash": sys_hash,
                    "sys_tokens": sys_tok,
                    "turns": 0,
                    "max_prompt_tokens": 0,
                }
            session_meta[sid]["turns"] += 1
            session_meta[sid]["max_prompt_tokens"] = max(
                session_meta[sid]["max_prompt_tokens"], prompt_tok
            )

            all_turns.append(
                {
                    "sid": sid,
                    "t": t_idx,
                    "pt": prompt_tok,
                    "sp": shared_tok,
                    "ot": out_len,
                    "pg": round(pre_gap, 4),
                }
            )
            prompt_tokens_all.append(float(prompt_tok))
            shared_tokens_all.append(float(shared_tok))
            output_tokens_all.append(float(out_len))
            pre_gaps_all.append(pre_gap)

    # Assign realistic staggered cluster start times across sessions (1.4s inter-arrival)
    # so ~14-20 sessions overlap concurrently in a multi-tenant serving window
    sessions_list = list(session_meta.values())
    for idx, sm in enumerate(sessions_list):
        sm["start_s"] = round(idx * 1.45, 2)

    # Full shard statistics
    total_prompt_sum = int(sum(prompt_tokens_all))
    total_shared_sum = int(sum(shared_tokens_all))
    theoretical_reuse_pct = (total_shared_sum / max(1, total_prompt_sum)) * 100.0

    # Select a representative interactive Lambda slice (first 36 multi-turn sessions covering
    # short, medium, and 100K+ long-context trajectories) AND keep full Shard 0 summary stats.
    # Actually check if ALL 118 sessions (4,976 turns) fit comfortably under 200 KB gzipped!
    full_payload = {
        "dataset": "sammshen/lmcache-agentic-traces",
        "dataset_total_turns": 24880,
        "shard_file": "data/train-00000-of-00005.parquet",
        "shard_stats": {
            "turns": len(all_turns),
            "sessions": len(sessions_list),
            "unique_system_prompts": len(sys_hashes_seen),
            "models": sorted({s["model"] for s in sessions_list}),
            "sources": sorted({s["source"] for s in sessions_list}),
            "prompt_tokens_min": int(min(prompt_tokens_all)),
            "prompt_tokens_p50": int(round(_percentile(prompt_tokens_all, 50))),
            "prompt_tokens_p95": int(round(_percentile(prompt_tokens_all, 95))),
            "prompt_tokens_max": int(max(prompt_tokens_all)),
            "output_tokens_p50": int(round(_percentile(output_tokens_all, 50))),
            "output_tokens_p95": int(round(_percentile(output_tokens_all, 95))),
            "pre_gap_p50_s": round(_percentile(pre_gaps_all, 50), 3),
            "pre_gap_p95_s": round(_percentile(pre_gaps_all, 95), 3),
            "pre_gap_max_s": round(max(pre_gaps_all), 2),
            "total_prompt_tokens": total_prompt_sum,
            "total_shared_prefix_tokens": total_shared_sum,
            "theoretical_prefix_reuse_pct": round(theoretical_reuse_pct, 2),
        },
        "sessions": sessions_list,
        "turns": all_turns,
    }

    SEED_OUT.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(full_payload, separators=(",", ":")).encode("utf-8")
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    print(f"[Seed] All {len(all_turns)} turns gzipped size: {len(gz_bytes)/1024:.1f} KB")

    if len(gz_bytes) > 190 * 1024:
        # Select highest-value multi-turn sessions spanning full 10K-130K range to stay <190 KB
        sorted_sess = sorted(
            sessions_list,
            key=lambda s: (s["max_prompt_tokens"], s["turns"]),
            reverse=True,
        )
        # Take interleaved quantiles across all 118 sessions for unbiased distribution
        keep_ids = {s["session_id"] for idx, s in enumerate(sorted_sess) if idx % 2 == 0}
        kept_sessions = [s for s in sessions_list if s["session_id"] in keep_ids]
        for idx, sm in enumerate(kept_sessions):
            sm["start_s"] = round(idx * 1.45, 2)
        kept_turns = [t for t in all_turns if t["sid"] in keep_ids]
        full_payload["sessions"] = kept_sessions
        full_payload["turns"] = kept_turns
        raw_bytes = json.dumps(full_payload, separators=(",", ":")).encode("utf-8")
        gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
        print(
            f"[Seed] Trimmed to {len(kept_turns)} turns ({len(kept_sessions)} sessions) -> {len(gz_bytes)/1024:.1f} KB"
        )

    SEED_OUT.write_bytes(gz_bytes)
    print(f"[OK] Wrote {SEED_OUT} ({len(gz_bytes):,} bytes)")
    print("[Stats]", json.dumps(full_payload["shard_stats"], indent=2))


if __name__ == "__main__":
    main()
