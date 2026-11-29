"""Real multi-turn agentic KV-cache trace loader for PerfLens.

Loads compact block-prefix trace seeds extracted from Hugging Face dataset
`sammshen/lmcache-agentic-traces` (24,880 real multi-turn agentic turns).
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_SEED_PATH = DATA_DIR / "hf_lambda_seed.json.gz"
BENCHMARK_RESULTS_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "latest_results.json"


@dataclass(frozen=True)
class TraceTurn:
    turn_uid: int
    session_id: str
    source: str
    model: str
    turn_idx: int
    prompt_tokens: int
    shared_prefix_tokens: int
    system_prefix_hash: str
    system_prefix_tokens: int
    output_tokens: int
    pre_gap_s: float
    session_start_s: float

    @property
    def delta_tokens(self) -> int:
        return max(1, self.prompt_tokens - self.shared_prefix_tokens)


@lru_cache(maxsize=4)
def load_seed_bundle(path_str: Optional[str] = None) -> Dict[str, Any]:
    """Load the gzipped HF trace seed bundle into memory (cached per process)."""
    seed_path = Path(path_str) if path_str else DEFAULT_SEED_PATH
    if not seed_path.exists():
        raise FileNotFoundError(
            f"Missing HF trace seed at {seed_path}. Run scripts/ingest_hf_parquet.py first."
        )
    with gzip.open(seed_path, "rt", encoding="utf-8") as f:
        return json.load(f)


def load_trace_turns(path_str: Optional[str] = None) -> List[TraceTurn]:
    """Hydrate compact seed records into typed TraceTurn objects."""
    bundle = load_seed_bundle(path_str)
    sessions_meta = {s["session_id"]: s for s in bundle.get("sessions", [])}
    turns: List[TraceTurn] = []
    for idx, rec in enumerate(bundle.get("turns", [])):
        sid = rec["sid"]
        smeta = sessions_meta.get(sid, {})
        turns.append(
            TraceTurn(
                turn_uid=idx,
                session_id=sid,
                source=smeta.get("source", rec.get("src", "swebench")),
                model=smeta.get("model", rec.get("m", "minimax-m2.5")),
                turn_idx=int(rec["t"]),
                prompt_tokens=int(rec["pt"]),
                shared_prefix_tokens=int(rec["sp"]),
                system_prefix_hash=str(smeta.get("sys_hash", rec.get("sh", "sys_default"))),
                system_prefix_tokens=int(smeta.get("sys_tokens", rec.get("st", 1024))),
                output_tokens=max(1, int(rec["ot"])),
                pre_gap_s=max(0.0, float(rec["pg"])),
                session_start_s=float(smeta.get("start_s", 0.0)),
            )
        )
    return turns


def load_benchmark_results() -> Optional[Dict[str, Any]]:
    """Load precomputed full-shard benchmark JSON if present."""
    for candidate in (
        DATA_DIR / "benchmark_snapshot.json",
        BENCHMARK_RESULTS_PATH,
    ):
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as f:
                return json.load(f)
    return None
