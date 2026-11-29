# PerfLens — Multi-Turn LLM KV-Cache Prefix Scheduler & Hardware Roofline Profiler

**Live Interactive Workbench:** https://d1n2p9tgjdjwqo.cloudfront.net

PerfLens is an AI serving infrastructure simulator and hardware roofline profiler designed to evaluate multi-turn KV-cache prefix locality, HBM LRU eviction churn, and prefill/decode kernel bottlenecks on real multi-turn agentic traces.

Built directly over **`sammshen/lmcache-agentic-traces`** (`24,880` multi-turn agentic turns; full Shard 0 verified via DuckDB & PyArrow: **`4,976` turns**, **`118` SWE-bench sessions**, **`125.3M` prompt tokens**, **`96.51%` byte-level shareable prefix overlap**, and real inter-turn tool `pre_gap` timings).

![PerfLens Architecture](docs/architecture.svg)

## Core Engineering Capabilities

1. **Multi-Replica KV-Cache Prefix Scheduler (`perflens/scheduler.py`)**
   - Closed-loop continuous-batching discrete-event cluster simulator comparing **Round-Robin**, **Least-Loaded**, and **Radix-Tree Prefix-Affinity + Bounded Queue Spillover**.
   - Models per-replica **Leaf-First LRU Radix-Tree KV Caches** (`256`-token blocks, 70B BF16 GQA memory footprint), deduplicated shared system prompt roots, causal prefix matching, and eviction churn across real inter-turn `pre_gap` windows.
2. **Hardware Roofline & Kernel Bottleneck Analyzer (`perflens/roofline.py`)**
   - Exact BF16 GEMM + GQA FlashAttention arithmetic intensity (`FLOPs/Byte`), ridge points, prefill vs. decode operating points, batch-size sweeps (`B=1..256`), and HBM capacity checks across:
     - **NVIDIA H200 SXM**: `989 TFLOP/s BF16`, `4.80 TB/s HBM3e`, `141 GB HBM3e` (Ridge: `206.0 FLOPs/Byte`)
     - **Google TPU v5p**: `459 TFLOP/s BF16`, `2.76 TB/s HBM`, `95 GB HBM`, `4800 Gbps ICI` (Ridge: `166.3 FLOPs/Byte`)
     - **AWS Trainium2**: `650 TFLOP/s BF16`, `2.90 TB/s HBM`, `96 GB HBM`, `NeuronLink v3` (Ridge: `224.1 FLOPs/Byte`)
3. **Interactive Editorial Workbench & Serverless API (`perflens/server.py`, `web/index.html`)**
   - `GET /api/health` · `GET /api/overview`
   - `POST /api/simulate/scheduler` — live 4,976-turn replay across replica count, KV HBM budget, context scale, and routing policy (`~200 ms` full 3-policy comparison)
   - `POST /api/analyze/roofline` — live log-log roofline plot, batch-size trajectory, and 3-accelerator comparison
   - `POST /api/diagnose/live` — on-demand root-cause performance recommendations via Amazon Bedrock (`us.amazon.nova-lite-v1:0`) with deterministic roofline fallback

## Measured Benchmark Results (`sammshen/lmcache-agentic-traces` Shard 0)

All numbers below are reproducible via `uv run --with duckdb --with pyarrow python3 benchmarks/run_benchmarks.py` and recorded in [`benchmarks/latest_results.json`](benchmarks/latest_results.json):

| Cluster Configuration | Policy | Prefix Hit % | p50 TTFT | p95 TTFT | p99 TTFT | GPU Goodput | Eviction Churn | p95 Speedup vs RR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4× H200 SXM · 64 GB KV/replica** | Round-Robin | 69.36% | 305.9 ms | 3,128.3 ms | 4,912.2 ms | 21,273 tok/s | 30.05% | 1.00× |
| | Least-Loaded | 73.78% | 199.0 ms | 2,118.7 ms | 2,952.8 ms | 22,677 tok/s | 25.57% | 1.48× |
| | **Prefix-Affinity + LRU** | **95.92%** | **126.9 ms** | **321.6 ms** | **774.5 ms** | **32,504 tok/s** | **2.93%** | **9.73×** |
| **4× H200 SXM · 24 GB KV (HBM Pressure)** | Round-Robin | 37.72% | 1,848.1 ms | 7,765.5 ms | 10,145.8 ms | 14,902 tok/s | 62.13% | 1.00× |
| | **Prefix-Affinity + LRU** | **62.76%** | **555.4 ms** | **2,835.2 ms** | **3,767.8 ms** | **19,520 tok/s** | **36.94%** | **2.74×** |
| **8× H200 SXM · 64 GB KV · 1.75× (133K ctx)** | Round-Robin | 47.24% | 1,284.2 ms | 7,359.6 ms | 10,131.1 ms | 13,522 tok/s | 51.81% | 1.00× |
| | **Prefix-Affinity + LRU** | **96.24%** | **196.1 ms** | **514.9 ms** | **1,341.0 ms** | **25,086 tok/s** | **1.15%** | **14.29×** |
| **8× TPU v5p (v5p-8) · 48 GB KV** | Round-Robin | 49.06% | 2,216.6 ms | 8,707.7 ms | 11,484.1 ms | 11,880 tok/s | 49.55% | 1.00× |
| | **Prefix-Affinity + LRU** | **95.84%** | **214.0 ms** | **595.7 ms** | **1,467.7 ms** | **20,570 tok/s** | **1.25%** | **14.62×** |
| **6× Trainium2 (iso-FLOPs) · 48 GB KV** | Round-Robin | 48.09% | 1,724.5 ms | 10,170.3 ms | 14,016.0 ms | 13,803 tok/s | 50.81% | 1.00× |
| | **Prefix-Affinity + LRU** | **95.62%** | **175.4 ms** | **523.1 ms** | **1,347.9 ms** | **24,023 tok/s** | **2.02%** | **19.44×** |

### Shard 0 Real Trace Distribution (`sammshen/lmcache-agentic-traces`)

- **Turns / Sessions**: `4,976` turns across `118` SWE-bench OpenHands sessions (`minimax-m2.5`)
- **Prompt Context Length**: min `9,144` · p50 `23,720` · p95 `43,236` · max `75,990` tokens (scalable to `152K` via `context_scale`)
- **Total Prompt / Shared Prefix Tokens**: `125,280,700` total · `120,906,805` shared (`96.51%` theoretical prefix reuse)
- **Inter-Turn `pre_gap`**: p50 `0.705 s` · p95 `1.730 s` · max `1,511.37 s`
- **Compact Lambda Seed**: `perflens/data/hf_lambda_seed.json.gz` (`72.8 KB` gzipped, containing all `4,976` Shard 0 turns; raw Parquet files in `data/hf_parquet/` are gitignored)

## Running Locally

```bash
# 1. Start the interactive PerfLens workbench & API server
python3 -m perflens.server
# Open http://127.0.0.1:8787

# 2. Run the unit & integration test suite
python3 -m unittest discover -s tests -v

# 3. Re-run reproducible benchmarks (with DuckDB & PyArrow verification)
uv run --with duckdb --with pyarrow python3 benchmarks/run_benchmarks.py

# 4. Regenerate the Excalidraw architecture board (SVG + .excalidraw)
python3 scripts/generate_excalidraw_diagram.py
```

## Serverless AWS Deployment (`$0.00/mo` Idle)

```bash
chmod +x infra/deploy_cloudfront.sh
./infra/deploy_cloudfront.sh
```

Provisions a private S3 bucket (`perflens-web-796330847946-us-west-2`) behind CloudFront Origin Access Control (OAC), an AWS Lambda Function URL (`perflens-api-origin`) handling `/api/*`, and on-demand Amazon Bedrock Nova Lite diagnostics.
