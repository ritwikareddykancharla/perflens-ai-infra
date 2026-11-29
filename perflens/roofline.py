"""Hardware Roofline & Kernel Bottleneck Analyzer for LLM Inference Serving.

Models BF16 dense GEMM + GQA FlashAttention arithmetic intensity, ridge points,
prefill vs. decode operating points, batch-size scaling, and end-to-end
straggler latency waterfalls across NVIDIA H200 SXM, Google TPU v5p, and
AWS Trainium2.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class AcceleratorSpec:
    id: str
    name: str
    vendor: str
    peak_tflops_bf16: float
    hbm_bw_tb_s: float
    hbm_capacity_gb: float
    interconnect_bw_gb_s: float
    interconnect_name: str
    prefill_kernel_eff: float
    decode_kernel_eff: float
    tdp_watts: int

    @property
    def ridge_point(self) -> float:
        """Compute-to-memory balance point in FLOPs / Byte."""
        return self.peak_tflops_bf16 / self.hbm_bw_tb_s


ACCELERATORS: Dict[str, AcceleratorSpec] = {
    "h200": AcceleratorSpec(
        id="h200",
        name="NVIDIA H200 SXM",
        vendor="NVIDIA",
        peak_tflops_bf16=989.0,
        hbm_bw_tb_s=4.80,
        hbm_capacity_gb=141.0,
        interconnect_bw_gb_s=900.0,
        interconnect_name="NVLink 4",
        prefill_kernel_eff=0.72,
        decode_kernel_eff=0.76,
        tdp_watts=700,
    ),
    "tpu_v5p": AcceleratorSpec(
        id="tpu_v5p",
        name="Google TPU v5p",
        vendor="Google Cloud",
        peak_tflops_bf16=459.0,
        hbm_bw_tb_s=2.76,
        hbm_capacity_gb=95.0,
        interconnect_bw_gb_s=600.0,  # 4800 Gbps ICI bidirectional -> 600 GB/s
        interconnect_name="3D Torus ICI (4800 Gbps)",
        prefill_kernel_eff=0.75,
        decode_kernel_eff=0.80,
        tdp_watts=450,
    ),
    "trainium2": AcceleratorSpec(
        id="trainium2",
        name="AWS Trainium2",
        vendor="AWS Annapurna Labs",
        peak_tflops_bf16=650.0,
        hbm_bw_tb_s=2.90,
        hbm_capacity_gb=96.0,
        interconnect_bw_gb_s=1000.0,
        interconnect_name="NeuronLink v3",
        prefill_kernel_eff=0.69,
        decode_kernel_eff=0.74,
        tdp_watts=550,
    ),
}

# Reference 70B BF16 GQA Transformer (Llama-3.1-70B class) sharded across TP=4 per chip
MODEL_PROFILE: Dict[str, Any] = {
    "name": "70B GQA Transformer (BF16, TP=4 shard)",
    "total_params_b": 70.0,
    "tp_degree": 4,
    "params_per_chip_b": 17.5,
    "num_layers": 80,
    "d_model": 8192,
    "num_q_heads": 64,
    "num_kv_heads": 8,
    "head_dim": 128,
    "bytes_per_param": 2,  # BF16
}

# Per-chip KV cache bytes per token (TP=4 -> 2 KV heads per chip, K+V, 80 layers, 128 dim, BF16)
KV_BYTES_PER_TOKEN_SHARD = (
    2
    * MODEL_PROFILE["num_layers"]
    * (MODEL_PROFILE["num_kv_heads"] // MODEL_PROFILE["tp_degree"])
    * MODEL_PROFILE["head_dim"]
    * MODEL_PROFILE["bytes_per_param"]
)  # 81,920 bytes/token per chip (~80 KB/tok/chip, 320 KB/tok full TP=4 replica)

WEIGHT_BYTES_PER_CHIP = int(
    MODEL_PROFILE["params_per_chip_b"] * 1e9 * MODEL_PROFILE["bytes_per_param"]
)  # 35 GB per chip


def get_accelerator(accelerator_id: str) -> AcceleratorSpec:
    key = (accelerator_id or "h200").strip().lower()
    if key not in ACCELERATORS:
        raise ValueError(
            f"Unsupported accelerator '{accelerator_id}'. Choose one of: {list(ACCELERATORS.keys())}"
        )
    return ACCELERATORS[key]


def _roofline_attainable(spec: AcceleratorSpec, ai: float, eff: float) -> Dict[str, Any]:
    """Compute theoretical and kernel-efficiency-adjusted attainable TFLOP/s."""
    ridge = spec.ridge_point
    mem_ceiling = ai * spec.hbm_bw_tb_s  # TFLOP/s
    theoretical_tflops = min(spec.peak_tflops_bf16, mem_ceiling)
    achieved_tflops = theoretical_tflops * eff
    if ai < ridge * 0.92:
        regime = "memory_bound"
    elif ai > ridge * 1.08:
        regime = "compute_bound"
    else:
        regime = "ridge_transition"
    mfu_pct = (achieved_tflops / spec.peak_tflops_bf16) * 100.0
    bw_util_pct = min(100.0, (achieved_tflops / max(mem_ceiling, 1e-9)) * 100.0)
    return {
        "arithmetic_intensity": round(ai, 2),
        "theoretical_tflops": round(theoretical_tflops, 2),
        "achieved_tflops": round(achieved_tflops, 2),
        "mfu_pct": round(mfu_pct, 2),
        "hbm_bw_util_pct": round(bw_util_pct, 2),
        "regime": regime,
        "headroom_to_ridge_x": round(ridge / max(ai, 1e-6), 2),
    }


def _compute_phase_metrics(
    spec: AcceleratorSpec,
    batch_size: int,
    seq_len: int,
    kv_hit_rate: float,
) -> Dict[str, Any]:
    """Exact prefill and decode FLOPs, bytes transferred, AI, and kernel latency."""
    b = max(1, min(512, int(batch_size)))
    s = max(128, min(262144, int(seq_len)))
    hit = max(0.0, min(0.99, float(kv_hit_rate)))

    params_shard = MODEL_PROFILE["params_per_chip_b"] * 1e9
    layers = MODEL_PROFILE["num_layers"]
    d_shard = MODEL_PROFILE["d_model"] // MODEL_PROFILE["tp_degree"]

    # --- PREFILL (only uncached suffix tokens need projection & KV write) ---
    uncached_tokens = max(32, int(round(s * (1.0 - hit))))
    cached_tokens = max(0, s - uncached_tokens)

    # Dense GEMM FLOPs: 2 * P_shard * B * S_uncached
    prefill_gemm_flops = 2.0 * params_shard * b * uncached_tokens
    # Causal attention FLOPs across full context (cached + uncached causal triangle)
    avg_attend_len = cached_tokens + 0.5 * uncached_tokens
    prefill_attn_flops = 4.0 * layers * d_shard * b * uncached_tokens * avg_attend_len
    prefill_total_flops = prefill_gemm_flops + prefill_attn_flops

    # HBM traffic: read weights once + read cached KV + write new KV + activation traffic
    kv_read_bytes = b * cached_tokens * KV_BYTES_PER_TOKEN_SHARD
    kv_write_bytes = b * uncached_tokens * KV_BYTES_PER_TOKEN_SHARD
    activation_bytes = b * uncached_tokens * d_shard * 2 * 6  # QKV + resid + MLP intermediates
    prefill_bytes = WEIGHT_BYTES_PER_CHIP + kv_read_bytes + kv_write_bytes + activation_bytes
    prefill_ai = prefill_total_flops / max(prefill_bytes, 1.0)
    prefill_roof = _roofline_attainable(spec, prefill_ai, spec.prefill_kernel_eff)

    # Prefill wall-clock latency (ms)
    prefill_time_ms = (prefill_total_flops / (prefill_roof["achieved_tflops"] * 1e12)) * 1000.0
    # Add TP AllReduce collective overhead per layer (80 layers * 2 allreduces)
    allreduce_bytes = b * uncached_tokens * MODEL_PROFILE["d_model"] * 2 * 2 * layers * 0.75
    allreduce_ms = (allreduce_bytes / (spec.interconnect_bw_gb_s * 1e9)) * 1000.0
    prefill_total_ms = prefill_time_ms + allreduce_ms

    # Baseline (cold cache, hit=0) prefill latency for exact speedup comparison
    cold_gemm_flops = 2.0 * params_shard * b * s
    cold_attn_flops = 4.0 * layers * d_shard * b * s * (0.5 * s)
    cold_flops = cold_gemm_flops + cold_attn_flops
    cold_bytes = WEIGHT_BYTES_PER_CHIP + b * s * KV_BYTES_PER_TOKEN_SHARD + b * s * d_shard * 12
    cold_ai = cold_flops / max(cold_bytes, 1.0)
    cold_roof = _roofline_attainable(spec, cold_ai, spec.prefill_kernel_eff)
    cold_prefill_ms = (
        (cold_flops / (cold_roof["achieved_tflops"] * 1e12)) * 1000.0
        + ((b * s * MODEL_PROFILE["d_model"] * 4 * layers * 0.75) / (spec.interconnect_bw_gb_s * 1e9))
        * 1000.0
    )

    # --- DECODE (1 token per active sequence in batch, attending over full seq_len) ---
    decode_gemm_flops = 2.0 * params_shard * b
    decode_attn_flops = 4.0 * layers * d_shard * b * s
    decode_total_flops = decode_gemm_flops + decode_attn_flops

    decode_kv_read_bytes = b * s * KV_BYTES_PER_TOKEN_SHARD
    decode_bytes = WEIGHT_BYTES_PER_CHIP + decode_kv_read_bytes + (b * d_shard * 12)
    decode_ai = decode_total_flops / max(decode_bytes, 1.0)
    decode_roof = _roofline_attainable(spec, decode_ai, spec.decode_kernel_eff)

    decode_tpot_ms = (decode_total_flops / (decode_roof["achieved_tflops"] * 1e12)) * 1000.0
    decode_allreduce_ms = (
        (b * MODEL_PROFILE["d_model"] * 4 * layers * 0.75) / (spec.interconnect_bw_gb_s * 1e9)
    ) * 1000.0
    decode_step_ms = decode_tpot_ms + decode_allreduce_ms
    decode_tok_s = (b / max(decode_step_ms / 1000.0, 1e-6))

    # HBM KV-cache footprint check
    kv_footprint_gb = (b * s * KV_BYTES_PER_TOKEN_SHARD) / (1024.0 ** 3)
    weights_gb = WEIGHT_BYTES_PER_CHIP / (1024.0 ** 3)
    hbm_used_gb = weights_gb + kv_footprint_gb
    hbm_headroom_gb = spec.hbm_capacity_gb - hbm_used_gb
    hbm_pressure_pct = min(140.0, (hbm_used_gb / spec.hbm_capacity_gb) * 100.0)

    return {
        "prefill": {
            **prefill_roof,
            "uncached_tokens": uncached_tokens,
            "cached_tokens": cached_tokens,
            "flops_t": round(prefill_total_flops / 1e12, 3),
            "bytes_gb": round(prefill_bytes / 1e9, 3),
            "kernel_ms": round(prefill_time_ms, 2),
            "collective_ms": round(allreduce_ms, 2),
            "total_ttft_ms": round(prefill_total_ms, 2),
            "cold_cache_ttft_ms": round(cold_prefill_ms, 2),
            "kv_cache_speedup_x": round(cold_prefill_ms / max(prefill_total_ms, 0.01), 2),
            "effective_prefill_tok_s": round(
                (b * s) / max(prefill_total_ms / 1000.0, 1e-6), 1
            ),
        },
        "decode": {
            **decode_roof,
            "flops_g": round(decode_total_flops / 1e9, 3),
            "bytes_gb": round(decode_bytes / 1e9, 3),
            "tpot_ms": round(decode_step_ms, 2),
            "throughput_tok_s": round(decode_tok_s, 1),
            "per_user_tok_s": round(decode_tok_s / b, 1),
            "kv_read_share_pct": round((decode_kv_read_bytes / max(decode_bytes, 1.0)) * 100.0, 1),
        },
        "memory": {
            "weights_gb": round(weights_gb, 2),
            "kv_cache_gb": round(kv_footprint_gb, 2),
            "total_hbm_used_gb": round(hbm_used_gb, 2),
            "hbm_capacity_gb": spec.hbm_capacity_gb,
            "hbm_headroom_gb": round(hbm_headroom_gb, 2),
            "hbm_pressure_pct": round(hbm_pressure_pct, 1),
            "fits_in_hbm": hbm_headroom_gb >= 0.0,
        },
    }


def analyze_roofline(
    accelerator: str = "h200",
    batch_size: int = 16,
    seq_len: int = 32768,
    kv_hit_rate: float = 0.82,
    output_tokens: int = 128,
    pre_gap_ms: float = 680.0,
    queue_ms: float = 42.0,
) -> Dict[str, Any]:
    """Run full roofline analysis, batch sensitivity sweep, cross-chip comparison, and waterfall."""
    spec = get_accelerator(accelerator)
    b = max(1, min(512, int(batch_size)))
    s = max(128, min(262144, int(seq_len)))
    hit = max(0.0, min(0.99, float(kv_hit_rate)))

    phases = _compute_phase_metrics(spec, b, s, hit)

    # Log-spaced roofline envelope curve from AI = 0.5 to 2048 FLOPs/Byte
    ai_grid = [0.5, 1, 2, 4, 8, 16, 32, 64, 100, 150, round(spec.ridge_point, 2), 300, 512, 1024, 2048]
    ai_grid = sorted(set(ai_grid))
    roofline_curve = [
        {
            "ai": ai,
            "roof_tflops": round(min(spec.peak_tflops_bf16, ai * spec.hbm_bw_tb_s), 2),
            "practical_tflops": round(
                min(spec.peak_tflops_bf16, ai * spec.hbm_bw_tb_s) * spec.prefill_kernel_eff, 2
            ),
        }
        for ai in ai_grid
    ]

    # Batch-size sensitivity sweep
    batch_sweep: List[Dict[str, Any]] = []
    for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        m = _compute_phase_metrics(spec, bs, s, hit)
        batch_sweep.append(
            {
                "batch_size": bs,
                "decode_ai": m["decode"]["arithmetic_intensity"],
                "decode_tflops": m["decode"]["achieved_tflops"],
                "decode_mfu_pct": m["decode"]["mfu_pct"],
                "decode_tpot_ms": m["decode"]["tpot_ms"],
                "decode_tok_s": m["decode"]["throughput_tok_s"],
                "decode_regime": m["decode"]["regime"],
                "prefill_ai": m["prefill"]["arithmetic_intensity"],
                "prefill_ttft_ms": m["prefill"]["total_ttft_ms"],
                "fits_in_hbm": m["memory"]["fits_in_hbm"],
            }
        )

    # Side-by-side comparison across all 3 accelerators
    comparison: List[Dict[str, Any]] = []
    for acc_id in ("h200", "tpu_v5p", "trainium2"):
        sp = ACCELERATORS[acc_id]
        cm = _compute_phase_metrics(sp, b, s, hit)
        comparison.append(
            {
                "id": sp.id,
                "name": sp.name,
                "vendor": sp.vendor,
                "peak_tflops_bf16": sp.peak_tflops_bf16,
                "hbm_bw_tb_s": sp.hbm_bw_tb_s,
                "hbm_capacity_gb": sp.hbm_capacity_gb,
                "ridge_point": round(sp.ridge_point, 2),
                "prefill_ttft_ms": cm["prefill"]["total_ttft_ms"],
                "prefill_ai": cm["prefill"]["arithmetic_intensity"],
                "prefill_regime": cm["prefill"]["regime"],
                "decode_tpot_ms": cm["decode"]["tpot_ms"],
                "decode_tok_s": cm["decode"]["throughput_tok_s"],
                "decode_ai": cm["decode"]["arithmetic_intensity"],
                "decode_regime": cm["decode"]["regime"],
                "kv_cache_speedup_x": cm["prefill"]["kv_cache_speedup_x"],
                "fits_in_hbm": cm["memory"]["fits_in_hbm"],
                "tok_per_watt": round(cm["decode"]["throughput_tok_s"] / sp.tdp_watts, 2),
            }
        )

    # Straggler waterfall breakdown (Queue vs Prefill Recompute vs Decode vs Tool pre_gap)
    decode_total_ms = phases["decode"]["tpot_ms"] * max(1, int(output_tokens))
    prefill_ms = phases["prefill"]["total_ttft_ms"]
    waterfall_total = max(1.0, queue_ms + prefill_ms + decode_total_ms + pre_gap_ms)
    waterfall = [
        {
            "stage": "Tool / Client pre_gap",
            "key": "pre_gap",
            "ms": round(pre_gap_ms, 1),
            "share_pct": round((pre_gap_ms / waterfall_total) * 100.0, 1),
            "detail": "Inter-turn agent tool execution & environment I/O wait (KV cache ages in HBM)",
        },
        {
            "stage": "Scheduler Queue Wait",
            "key": "queue",
            "ms": round(queue_ms, 1),
            "share_pct": round((queue_ms / waterfall_total) * 100.0, 1),
            "detail": "Replica ingress wait before continuous-batching admission",
        },
        {
            "stage": "Prefill Recompute",
            "key": "prefill",
            "ms": round(prefill_ms, 1),
            "share_pct": round((prefill_ms / waterfall_total) * 100.0, 1),
            "detail": f"{phases['prefill']['uncached_tokens']:,} uncached tokens recomputed ({int(hit*100)}% prefix hit)",
        },
        {
            "stage": "Autoregressive Decode",
            "key": "decode",
            "ms": round(decode_total_ms, 1),
            "share_pct": round((decode_total_ms / waterfall_total) * 100.0, 1),
            "detail": f"{output_tokens} output tokens @ {phases['decode']['tpot_ms']:.2f} ms/tok ({phases['decode']['regime'].replace('_', ' ')})",
        },
    ]

    # Actionable engineering verdict
    bottlenecks: List[str] = []
    if not phases["memory"]["fits_in_hbm"]:
        bottlenecks.append(
            f"HBM OOM risk: {phases['memory']['total_hbm_used_gb']:.1f} GB exceeds {spec.hbm_capacity_gb:.0f} GB — reduce batch size or enable FP8 KV quantization."
        )
    if phases["decode"]["regime"] == "memory_bound":
        bottlenecks.append(
            f"Decode is HBM bandwidth-bound (AI={phases['decode']['arithmetic_intensity']} vs ridge {spec.ridge_point:.1f} FLOPs/B); KV read accounts for {phases['decode']['kv_read_share_pct']}% of HBM bytes."
        )
    if hit < 0.65:
        bottlenecks.append(
            f"Low prefix hit rate ({hit*100:.0f}%) leaves {phases['prefill']['uncached_tokens']:,} tokens recomputed; enabling Radix-Tree prefix affinity unlocks up to {phases['prefill']['kv_cache_speedup_x']:.1f}x TTFT reduction."
        )
    if not bottlenecks:
        bottlenecks.append(
            f"Balanced operating point on {spec.name}: prefill is {phases['prefill']['regime'].replace('_',' ')} ({phases['prefill']['kv_cache_speedup_x']:.1f}x KV speedup) and decode sustains {phases['decode']['throughput_tok_s']:.0f} tok/s."
        )

    return {
        "accelerator": {
            **asdict(spec),
            "ridge_point": round(spec.ridge_point, 2),
        },
        "model_profile": MODEL_PROFILE,
        "inputs": {
            "accelerator": spec.id,
            "batch_size": b,
            "seq_len": s,
            "kv_hit_rate": round(hit, 4),
            "output_tokens": int(output_tokens),
        },
        "prefill": phases["prefill"],
        "decode": phases["decode"],
        "memory": phases["memory"],
        "roofline_curve": roofline_curve,
        "batch_sweep": batch_sweep,
        "comparison": comparison,
        "waterfall": {
            "total_ms": round(waterfall_total, 1),
            "stages": waterfall,
        },
        "bottlenecks": bottlenecks,
    }


def list_accelerators() -> List[Dict[str, Any]]:
    return [
        {**asdict(spec), "ridge_point": round(spec.ridge_point, 2)}
        for spec in ACCELERATORS.values()
    ]
