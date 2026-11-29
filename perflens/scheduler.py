"""Multi-Replica LLM KV-Cache Prefix Scheduler & Radix-Tree LRU Simulator.

Compares three inference cluster routing policies on real multi-turn agentic
traces from `sammshen/lmcache-agentic-traces`:
  1. `round_robin`     - Stateless cyclic replica assignment
  2. `least_loaded`    - Earliest-prefill-slot load balancing (KV-oblivious)
  3. `prefix_affinity` - Global Radix-Tree prefix-aware routing with bounded
                         queue spillover and leaf-first LRU KV eviction

Models realistic continuous-batching replica execution:
  - Chunked prefill serializes on the replica's compute stream.
  - Autoregressive decode runs concurrently across up to `MAX_BATCH_SLOTS`
    active sequences per replica, with bandwidth contention scaling smoothly.
  - Each replica maintains a bounded-HBM RadixTreeKVCache (256-token blocks,
    70B BF16 GQA KV footprint) with leaf-first LRU eviction.
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from perflens.roofline import AcceleratorSpec, get_accelerator
from perflens.traces import TraceTurn, load_trace_turns

BLOCK_TOKENS = 256
# 70B BF16 GQA (8 KV heads, 80 layers, 128 head_dim, K+V, 2 bytes) = 327,680 B/token
KV_BYTES_PER_TOKEN = 327_680
BLOCK_BYTES = BLOCK_TOKENS * KV_BYTES_PER_TOKEN  # 83,886,080 B (~80 MiB per 256-tok block)
BLOCK_GB = BLOCK_BYTES / (1024.0 ** 3)  # ~0.078125 GiB

MAX_BATCH_SLOTS = 24
SESSION_ARRIVAL_INTERVAL_S = 14.0  # Realistic multi-tenant SWE-bench session start cadence
VALID_POLICIES = ("round_robin", "least_loaded", "prefix_affinity")


@dataclass
class RadixBranch:
    """Cached KV prefix chain (shared system root or session branch) in replica HBM."""

    branch_key: str
    is_system: bool
    num_blocks: int
    last_access_s: float
    parent_sys_key: Optional[str] = None
    parent_sys_blocks: int = 0


class RadixTreeKVCache:
    """Leaf-first LRU Radix-Tree KV-Cache resident in one replica's HBM.

    Models SGLang RadixAttention / LMCache block semantics:
    - System prompt roots are deduplicated across sessions sharing `system_prefix_hash`.
    - Each session branch stores contiguous delta blocks `[sys_blocks .. total_blocks)`.
    - Prefix matching walks contiguously from block 0 (causal attention requirement).
    - Under HBM capacity pressure, leaf blocks of the least-recently-used session branch
      are evicted first, preserving hot shared system roots while reclaiming stale turns.
    """

    def __init__(self, capacity_gb: float) -> None:
        self.capacity_gb = max(4.0, float(capacity_gb))
        self.max_blocks = max(16, int(self.capacity_gb / BLOCK_GB))
        self.sys_roots: Dict[str, RadixBranch] = {}
        self.sessions: Dict[str, RadixBranch] = {}
        self.used_blocks: int = 0
        self.evicted_blocks: int = 0
        self.eviction_events: int = 0
        self.evicted_sessions: set[str] = set()

    def match_prefix_blocks(
        self,
        session_id: str,
        sys_hash: str,
        sys_blocks: int,
        shared_prefix_blocks: int,
        prompt_blocks: int,
    ) -> Tuple[int, bool]:
        """Return (contiguous_hit_blocks, had_prior_eviction_for_session)."""
        had_eviction = session_id in self.evicted_sessions

        sys_branch = self.sys_roots.get(sys_hash)
        sys_hit = min(sys_blocks, sys_branch.num_blocks) if sys_branch else 0
        if sys_hit < sys_blocks:
            return min(sys_hit, prompt_blocks), had_eviction

        sess_branch = self.sessions.get(session_id)
        if not sess_branch or shared_prefix_blocks <= sys_blocks:
            return min(sys_hit, prompt_blocks), had_eviction

        needed_sess_blocks = max(0, shared_prefix_blocks - sys_blocks)
        sess_hit = min(needed_sess_blocks, sess_branch.num_blocks)
        return min(sys_hit + sess_hit, prompt_blocks), had_eviction

    def insert_and_touch(
        self,
        session_id: str,
        sys_hash: str,
        sys_blocks: int,
        total_blocks: int,
        now_s: float,
    ) -> int:
        """Insert/extend KV blocks for this turn, evicting LRU leaves if over HBM cap."""
        sys_blocks = max(1, min(sys_blocks, total_blocks))
        sess_blocks = max(0, total_blocks - sys_blocks)

        existing_sys = self.sys_roots.get(sys_hash)
        if existing_sys is None:
            self.sys_roots[sys_hash] = RadixBranch(
                branch_key=sys_hash,
                is_system=True,
                num_blocks=sys_blocks,
                last_access_s=now_s,
            )
            self.used_blocks += sys_blocks
        else:
            if sys_blocks > existing_sys.num_blocks:
                self.used_blocks += sys_blocks - existing_sys.num_blocks
                existing_sys.num_blocks = sys_blocks
            existing_sys.last_access_s = now_s

        existing_sess = self.sessions.get(session_id)
        if existing_sess is None:
            if sess_blocks > 0:
                self.sessions[session_id] = RadixBranch(
                    branch_key=session_id,
                    is_system=False,
                    num_blocks=sess_blocks,
                    last_access_s=now_s,
                    parent_sys_key=sys_hash,
                    parent_sys_blocks=sys_blocks,
                )
                self.used_blocks += sess_blocks
        else:
            if sess_blocks > existing_sess.num_blocks:
                self.used_blocks += sess_blocks - existing_sess.num_blocks
                existing_sess.num_blocks = sess_blocks
            existing_sess.last_access_s = now_s

        if self.used_blocks > self.max_blocks:
            return self._evict_until_fit(protected_session=session_id, protected_sys=sys_hash)
        return 0

    def _evict_until_fit(self, protected_session: str, protected_sys: str) -> int:
        """Evict leaf blocks from coldest non-active branches until within HBM budget."""
        evicted_total = 0
        overflow = self.used_blocks - self.max_blocks
        if overflow <= 0:
            return 0

        self.eviction_events += 1

        # 1. Evict coldest session leaf branches first
        cold_sessions = sorted(
            (b for sid, b in self.sessions.items() if sid != protected_session),
            key=lambda b: b.last_access_s,
        )
        for branch in cold_sessions:
            if overflow <= 0:
                break
            take = min(branch.num_blocks, overflow)
            branch.num_blocks -= take
            self.used_blocks -= take
            overflow -= take
            evicted_total += take
            self.evicted_sessions.add(branch.branch_key)
            if branch.num_blocks <= 0:
                self.sessions.pop(branch.branch_key, None)

        # 2. If still over capacity, evict coldest non-active system roots
        if overflow > 0:
            cold_roots = sorted(
                (b for sh, b in self.sys_roots.items() if sh != protected_sys),
                key=lambda b: b.last_access_s,
            )
            for root in cold_roots:
                if overflow <= 0:
                    break
                take = min(root.num_blocks, overflow)
                root.num_blocks -= take
                self.used_blocks -= take
                overflow -= take
                evicted_total += take
                if root.num_blocks <= 0:
                    self.sys_roots.pop(root.branch_key, None)

        # 3. Single turn exceeds total replica HBM -> trim active tail
        if overflow > 0 and protected_session in self.sessions:
            active = self.sessions[protected_session]
            take = min(active.num_blocks, overflow)
            active.num_blocks -= take
            self.used_blocks -= take
            evicted_total += take
            self.evicted_sessions.add(protected_session)

        self.evicted_blocks += evicted_total
        return evicted_total

    @property
    def occupancy_pct(self) -> float:
        return min(100.0, (self.used_blocks / max(1, self.max_blocks)) * 100.0)


@dataclass
class ReplicaState:
    replica_id: int
    cache: RadixTreeKVCache
    prefill_busy_until_s: float = 0.0
    active_decode_ends: List[float] = field(default_factory=list)  # min-heap of decode end times
    total_turns: int = 0
    total_prompt_tokens: int = 0
    total_hit_tokens: int = 0
    total_uncached_tokens: int = 0
    total_output_tokens: int = 0
    total_prefill_s: float = 0.0
    total_decode_s: float = 0.0
    total_queue_s: float = 0.0
    peak_occupancy_pct: float = 0.0
    active_sessions: set[str] = field(default_factory=set)

    def prune_finished_decodes(self, now_s: float) -> int:
        while self.active_decode_ends and self.active_decode_ends[0] <= now_s:
            heapq.heappop(self.active_decode_ends)
        return len(self.active_decode_ends)

    def earliest_slot_s(self, arrival_s: float) -> float:
        self.prune_finished_decodes(arrival_s)
        slot_ready = arrival_s
        if len(self.active_decode_ends) >= MAX_BATCH_SLOTS:
            slot_ready = max(slot_ready, self.active_decode_ends[0])
        return max(slot_ready, self.prefill_busy_until_s)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _hardware_service_rates(spec: AcceleratorSpec) -> Tuple[float, float, float]:
    """Derive replica prefill tok/s, cached KV attention tok/s, and decode tok/s from roofline spec."""
    # TP=4 replica chunked-prefill throughput (tok/s)
    prefill_recompute_tok_s = spec.peak_tflops_bf16 * spec.prefill_kernel_eff * 24.5
    # Cached prefix KV-read attention throughput (~22x faster than full prefill recompute)
    cached_read_tok_s = spec.hbm_bw_tb_s * 82_000.0
    # Per-request decode token rate under continuous batching (tok/s)
    decode_tok_s = spec.hbm_bw_tb_s * 16.5
    return prefill_recompute_tok_s, cached_read_tok_s, decode_tok_s


def _run_single_policy(
    turns: Sequence[TraceTurn],
    num_replicas: int,
    kv_cache_gb: float,
    policy: str,
    context_scale: float,
    spec: AcceleratorSpec,
) -> Dict[str, Any]:
    """Execute closed-loop continuous-batching discrete-event simulation for one policy."""
    if policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported policy '{policy}'. Choose one of {VALID_POLICIES}")

    replicas = [
        ReplicaState(replica_id=i, cache=RadixTreeKVCache(capacity_gb=kv_cache_gb))
        for i in range(num_replicas)
    ]

    prefill_tok_s, cached_tok_s, decode_tok_s = _hardware_service_rates(spec)

    # Group turns by session in turn order
    by_session: Dict[str, List[TraceTurn]] = defaultdict(list)
    for t in turns:
        by_session[t.session_id].append(t)
    session_ids = sorted(by_session.keys())
    for sid in session_ids:
        by_session[sid].sort(key=lambda x: x.turn_idx)

    # Stagger session starts so ~12-18 multi-turn SWE-bench sessions overlap concurrently
    heap: List[Tuple[float, str, int]] = []
    for idx, sid in enumerate(session_ids):
        start_s = idx * SESSION_ARRIVAL_INTERVAL_S
        heapq.heappush(heap, (start_s, sid, 0))

    rr_cursor = 0
    ttft_list: List[float] = []
    tpot_list: List[float] = []
    e2e_list: List[float] = []
    turn_records: List[Dict[str, Any]] = []

    total_prompt_tokens = 0
    total_hit_tokens = 0
    total_uncached_tokens = 0
    total_output_tokens = 0
    total_queue_ms = 0.0
    total_prefill_ms = 0.0
    total_decode_ms = 0.0
    sim_start_s: Optional[float] = None
    sim_end_s: float = 0.0

    # Bounded spillover guard: only abandon warm KV prefix if replica queue exceeds min queue by >1.2s
    spillover_guard_s = 1.2

    while heap:
        arrival_s, sid, local_idx = heapq.heappop(heap)
        turn = by_session[sid][local_idx]
        if sim_start_s is None:
            sim_start_s = arrival_s

        scaled_prompt = max(BLOCK_TOKENS, int(round(turn.prompt_tokens * context_scale)))
        scaled_shared = min(
            scaled_prompt,
            int(round(turn.shared_prefix_tokens * context_scale)),
        )
        scaled_sys = max(
            BLOCK_TOKENS,
            min(scaled_prompt, int(round(turn.system_prefix_tokens * context_scale))),
        )
        prompt_blocks = max(1, math.ceil(scaled_prompt / BLOCK_TOKENS))
        shared_blocks = max(0, scaled_shared // BLOCK_TOKENS)
        sys_blocks = max(1, min(prompt_blocks, scaled_sys // BLOCK_TOKENS))

        # --- Routing Decision ---
        if policy == "round_robin":
            chosen = replicas[rr_cursor % num_replicas]
            rr_cursor += 1
        elif policy == "least_loaded":
            chosen = min(
                replicas,
                key=lambda r: (
                    max(0.0, r.earliest_slot_s(arrival_s) - arrival_s),
                    len(r.active_decode_ends),
                    r.replica_id,
                ),
            )
        else:
            # Radix-Tree Prefix-Affinity + Load-Aware Bounded Spillover
            min_queue_s = min(max(0.0, r.earliest_slot_s(arrival_s) - arrival_s) for r in replicas)
            best_score = float("inf")
            chosen = replicas[0]
            for r in replicas:
                q_wait_s = max(0.0, r.earliest_slot_s(arrival_s) - arrival_s)
                hit_b, _ = r.cache.match_prefix_blocks(
                    session_id=sid,
                    sys_hash=turn.system_prefix_hash,
                    sys_blocks=sys_blocks,
                    shared_prefix_blocks=shared_blocks,
                    prompt_blocks=prompt_blocks,
                )
                est_hit_tok = min(scaled_prompt, hit_b * BLOCK_TOKENS)
                est_uncached_tok = max(16, scaled_prompt - est_hit_tok)
                est_prefill_s = (est_uncached_tok / prefill_tok_s) + (est_hit_tok / cached_tok_s)
                overload_pen = (
                    (q_wait_s - min_queue_s) * 2.5
                    if (q_wait_s - min_queue_s) > spillover_guard_s
                    else 0.0
                )
                # Slight tie-breaker favoring lower active batch depth when hits are tied (turn 0)
                batch_tiebreak = len(r.active_decode_ends) * 0.008 + r.cache.occupancy_pct * 0.0005
                est_ttft_s = q_wait_s + est_prefill_s + overload_pen + batch_tiebreak
                if est_ttft_s < best_score - 1e-9:
                    best_score = est_ttft_s
                    chosen = r

        # --- Execute on Chosen Replica ---
        hit_blocks, had_eviction = chosen.cache.match_prefix_blocks(
            session_id=sid,
            sys_hash=turn.system_prefix_hash,
            sys_blocks=sys_blocks,
            shared_prefix_blocks=shared_blocks,
            prompt_blocks=prompt_blocks,
        )
        hit_tokens = min(scaled_prompt, hit_blocks * BLOCK_TOKENS)
        uncached_tokens = max(16, scaled_prompt - hit_tokens)

        service_start_s = chosen.earliest_slot_s(arrival_s)
        queue_wait_s = max(0.0, service_start_s - arrival_s)
        concurrent_batch = chosen.prune_finished_decodes(service_start_s) + 1

        # Prefill compute time: quadratic attention component + slight concurrent-decode HBM contention
        long_ctx_factor = 1.0 + (scaled_prompt / 131_072.0) * 0.45
        decode_contention = 1.0 + 0.015 * max(0, concurrent_batch - 1)
        prefill_s = (
            ((uncached_tokens / prefill_tok_s) * long_ctx_factor + (hit_tokens / cached_tok_s))
            * decode_contention
            + 0.014  # fixed tokenization + kernel dispatch overhead (14ms)
        )

        # Decode time under continuous batching (bandwidth contention grows mildly with active batch)
        eff_decode_tok_s = decode_tok_s / (
            (1.0 + (scaled_prompt / 131_072.0) * 0.35) * (1.0 + 0.025 * max(0, concurrent_batch - 1))
        )
        decode_s = turn.output_tokens / max(eff_decode_tok_s, 1.0)

        first_token_s = service_start_s + prefill_s
        finish_s = first_token_s + decode_s

        # Update replica continuous-batching streams & Radix-Tree LRU cache
        evicted_now = chosen.cache.insert_and_touch(
            session_id=sid,
            sys_hash=turn.system_prefix_hash,
            sys_blocks=sys_blocks,
            total_blocks=prompt_blocks,
            now_s=finish_s,
        )
        chosen.prefill_busy_until_s = first_token_s
        heapq.heappush(chosen.active_decode_ends, finish_s)

        chosen.total_turns += 1
        chosen.total_prompt_tokens += scaled_prompt
        chosen.total_hit_tokens += hit_tokens
        chosen.total_uncached_tokens += uncached_tokens
        chosen.total_output_tokens += turn.output_tokens
        chosen.total_prefill_s += prefill_s
        chosen.total_decode_s += decode_s
        chosen.total_queue_s += queue_wait_s
        chosen.peak_occupancy_pct = max(chosen.peak_occupancy_pct, chosen.cache.occupancy_pct)
        chosen.active_sessions.add(sid)

        ttft_ms = (queue_wait_s + prefill_s) * 1000.0
        tpot_ms = (decode_s / max(1, turn.output_tokens)) * 1000.0
        e2e_ms = (queue_wait_s + prefill_s + decode_s) * 1000.0

        ttft_list.append(ttft_ms)
        tpot_list.append(tpot_ms)
        e2e_list.append(e2e_ms)

        total_prompt_tokens += scaled_prompt
        total_hit_tokens += hit_tokens
        total_uncached_tokens += uncached_tokens
        total_output_tokens += turn.output_tokens
        total_queue_ms += queue_wait_s * 1000.0
        total_prefill_ms += prefill_s * 1000.0
        total_decode_ms += decode_s * 1000.0
        sim_end_s = max(sim_end_s, finish_s)

        turn_records.append(
            {
                "session_id": sid,
                "source": turn.source,
                "model": turn.model,
                "turn_idx": turn.turn_idx,
                "replica_id": chosen.replica_id,
                "prompt_tokens": scaled_prompt,
                "hit_tokens": hit_tokens,
                "uncached_tokens": uncached_tokens,
                "output_tokens": turn.output_tokens,
                "kv_hit_pct": round((hit_tokens / max(1, scaled_prompt)) * 100.0, 1),
                "queue_ms": round(queue_wait_s * 1000.0, 1),
                "prefill_ms": round(prefill_s * 1000.0, 1),
                "decode_ms": round(decode_s * 1000.0, 1),
                "pre_gap_ms": round(turn.pre_gap_s * 1000.0, 1),
                "ttft_ms": round(ttft_ms, 1),
                "e2e_ms": round(e2e_ms, 1),
                "evicted_prior": had_eviction and turn.turn_idx > 0 and hit_tokens < scaled_shared,
                "evicted_blocks_on_turn": evicted_now,
            }
        )

        # Schedule next turn of this session using real inter-turn pre_gap_s
        next_idx = local_idx + 1
        if next_idx < len(by_session[sid]):
            next_turn = by_session[sid][next_idx]
            effective_gap_s = min(next_turn.pre_gap_s, 180.0)
            heapq.heappush(heap, (finish_s + effective_gap_s, sid, next_idx))

    wall_span_s = max(0.1, sim_end_s - (sim_start_s or 0.0))
    total_prefill_compute_s = sum(r.total_prefill_s for r in replicas)
    # Effective GPU busy seconds accounts for serialized prefill + batched decode cost (~1/8 shared)
    total_gpu_busy_s = sum(r.total_prefill_s + (r.total_decode_s * 0.18) for r in replicas)
    total_evicted_blocks = sum(r.cache.evicted_blocks for r in replicas)
    total_eviction_events = sum(r.cache.eviction_events for r in replicas)
    total_inserted_blocks = max(1, sum(math.ceil(r["prompt_tokens"] / BLOCK_TOKENS) for r in turn_records))

    prefix_hit_rate_pct = (total_hit_tokens / max(1, total_prompt_tokens)) * 100.0
    gpu_goodput_tok_s = (total_prompt_tokens + total_output_tokens) / max(0.01, total_gpu_busy_s)
    raw_compute_tok_s = (total_uncached_tokens + total_output_tokens) / max(0.01, total_gpu_busy_s)

    theoretical_shareable_tokens = sum(
        min(
            max(BLOCK_TOKENS, int(round(t.prompt_tokens * context_scale))),
            int(round(t.shared_prefix_tokens * context_scale)),
        )
        for t in turns
    )
    avoidable_recompute_tokens = max(0, theoretical_shareable_tokens - total_hit_tokens)
    compute_waste_pct = (avoidable_recompute_tokens / max(1, total_prompt_tokens)) * 100.0

    per_replica = []
    for r in replicas:
        r_hit_pct = (r.total_hit_tokens / max(1, r.total_prompt_tokens)) * 100.0
        r_busy_s = r.total_prefill_s + r.total_decode_s * 0.18
        r_util_pct = min(100.0, (r_busy_s / wall_span_s) * 100.0)
        per_replica.append(
            {
                "replica_id": r.replica_id,
                "label": f"GPU-{r.replica_id}",
                "turns_served": r.total_turns,
                "unique_sessions": len(r.active_sessions),
                "prefix_hit_rate_pct": round(r_hit_pct, 1),
                "kv_occupancy_pct": round(r.cache.occupancy_pct, 1),
                "peak_kv_occupancy_pct": round(r.peak_occupancy_pct, 1),
                "kv_used_gb": round(r.cache.used_blocks * BLOCK_GB, 2),
                "kv_capacity_gb": round(kv_cache_gb, 1),
                "evicted_blocks": r.cache.evicted_blocks,
                "eviction_events": r.cache.eviction_events,
                "avg_queue_ms": round((r.total_queue_s / max(1, r.total_turns)) * 1000.0, 1),
                "avg_prefill_ms": round((r.total_prefill_s / max(1, r.total_turns)) * 1000.0, 1),
                "utilization_pct": round(r_util_pct, 1),
                "cached_tokens_k": round((r.cache.used_blocks * BLOCK_TOKENS) / 1000.0, 1),
            }
        )

    stragglers = sorted(turn_records, key=lambda x: x["ttft_ms"], reverse=True)[:10]

    n_turns = len(turn_records)
    bucket_size = max(1, n_turns // 24)
    timeline = []
    for i in range(0, n_turns, bucket_size):
        chunk = turn_records[i : i + bucket_size]
        c_prompt = sum(x["prompt_tokens"] for x in chunk)
        c_hit = sum(x["hit_tokens"] for x in chunk)
        timeline.append(
            {
                "bucket": len(timeline) + 1,
                "turn_range": f"{i + 1}-{i + len(chunk)}",
                "hit_rate_pct": round((c_hit / max(1, c_prompt)) * 100.0, 1),
                "avg_ttft_ms": round(sum(x["ttft_ms"] for x in chunk) / len(chunk), 1),
                "p95_ttft_ms": round(_percentile([x["ttft_ms"] for x in chunk], 95), 1),
                "evictions": sum(x["evicted_blocks_on_turn"] for x in chunk),
            }
        )

    return {
        "policy": policy,
        "turns_simulated": n_turns,
        "sessions_simulated": len(by_session),
        "metrics": {
            "prefix_hit_rate_pct": round(prefix_hit_rate_pct, 2),
            "cached_tokens_saved": total_hit_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "total_uncached_tokens": total_uncached_tokens,
            "total_output_tokens": total_output_tokens,
            "evicted_blocks": total_evicted_blocks,
            "eviction_events": total_eviction_events,
            "eviction_churn_pct": round((total_evicted_blocks / total_inserted_blocks) * 100.0, 2),
            "ttft_p50_ms": round(_percentile(ttft_list, 50), 1),
            "ttft_p95_ms": round(_percentile(ttft_list, 95), 1),
            "ttft_p99_ms": round(_percentile(ttft_list, 99), 1),
            "ttft_mean_ms": round(sum(ttft_list) / max(1, len(ttft_list)), 1),
            "tpot_p50_ms": round(_percentile(tpot_list, 50), 2),
            "e2e_p95_ms": round(_percentile(e2e_list, 95), 1),
            "gpu_goodput_tok_s": round(gpu_goodput_tok_s, 1),
            "raw_compute_tok_s": round(raw_compute_tok_s, 1),
            "compute_waste_pct": round(compute_waste_pct, 2),
            "avg_queue_ms": round(total_queue_ms / max(1, n_turns), 1),
            "avg_prefill_ms": round(total_prefill_ms / max(1, n_turns), 1),
            "avg_decode_ms": round(total_decode_ms / max(1, n_turns), 1),
            "prefill_compute_s": round(total_prefill_compute_s, 1),
        },
        "per_replica": per_replica,
        "stragglers": stragglers,
        "timeline": timeline,
    }


def simulate_scheduler(
    num_replicas: int = 4,
    kv_cache_gb: float = 64.0,
    policy: str = "prefix_affinity",
    context_scale: float = 1.0,
    accelerator: str = "h200",
    turns: Optional[Sequence[TraceTurn]] = None,
    compare_all: bool = True,
) -> Dict[str, Any]:
    """Run multi-replica KV-cache simulation and optional 3-policy comparison."""
    n_rep = max(1, min(16, int(num_replicas)))
    kv_gb = max(8.0, min(256.0, float(kv_cache_gb)))
    scale = max(0.25, min(2.0, float(context_scale)))
    pol = (policy or "prefix_affinity").strip().lower()
    if pol not in VALID_POLICIES:
        raise ValueError(f"Unsupported policy '{policy}'. Choose one of {VALID_POLICIES}")

    spec = get_accelerator(accelerator)
    trace_turns = list(turns) if turns is not None else load_trace_turns()

    selected = _run_single_policy(
        turns=trace_turns,
        num_replicas=n_rep,
        kv_cache_gb=kv_gb,
        policy=pol,
        context_scale=scale,
        spec=spec,
    )

    comparisons: Dict[str, Any] = {}
    if compare_all:
        for p in VALID_POLICIES:
            if p == pol:
                comparisons[p] = selected["metrics"]
            else:
                res = _run_single_policy(
                    turns=trace_turns,
                    num_replicas=n_rep,
                    kv_cache_gb=kv_gb,
                    policy=p,
                    context_scale=scale,
                    spec=spec,
                )
                comparisons[p] = res["metrics"]

        rr = comparisons["round_robin"]
        pa = comparisons["prefix_affinity"]
        speedup = {
            "ttft_p50_reduction_x": round(rr["ttft_p50_ms"] / max(1.0, pa["ttft_p50_ms"]), 2),
            "ttft_p95_reduction_x": round(rr["ttft_p95_ms"] / max(1.0, pa["ttft_p95_ms"]), 2),
            "ttft_p99_reduction_x": round(rr["ttft_p99_ms"] / max(1.0, pa["ttft_p99_ms"]), 2),
            "goodput_gain_x": round(pa["gpu_goodput_tok_s"] / max(1.0, rr["gpu_goodput_tok_s"]), 2),
            "prefix_hit_gain_pp": round(pa["prefix_hit_rate_pct"] - rr["prefix_hit_rate_pct"], 2),
        }
    else:
        speedup = {}

    return {
        "config": {
            "num_replicas": n_rep,
            "kv_cache_gb": kv_gb,
            "policy": pol,
            "context_scale": scale,
            "accelerator": spec.id,
            "accelerator_name": spec.name,
            "block_tokens": BLOCK_TOKENS,
        },
        "selected": selected,
        "comparisons": comparisons,
        "speedup_vs_round_robin": speedup,
    }
