"""PerfLens HTTP Server & AWS Lambda Origin Handler.

Exposes:
  - GET  /api/health
  - GET  /api/overview
  - POST /api/simulate/scheduler
  - POST /api/analyze/roofline
  - POST /api/diagnose/live   (Amazon Bedrock Nova Lite with deterministic fallback)

Serves static workbench files from `web/` when run locally via `python3 -m perflens.server`.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from perflens.roofline import ACCELERATORS, analyze_roofline, list_accelerators
from perflens.scheduler import VALID_POLICIES, simulate_scheduler
from perflens.traces import load_benchmark_results, load_seed_bundle

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
BEDROCK_MODEL_ID = os.environ.get("PERFLENS_BEDROCK_MODEL", "us.amazon.nova-lite-v1:0")
BEDROCK_REGION = os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-west-2"))


def _json_response(status: int, payload: Dict[str, Any]) -> Tuple[int, Dict[str, str], bytes]:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "Content-Type,Authorization",
        "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
    }
    return status, headers, body


def _build_deterministic_diagnosis(context: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic roofline + KV-cache performance diagnosis grounded in real metrics."""
    sim = context.get("scheduler", {})
    roof = context.get("roofline", {})
    cfg = sim.get("config", {})
    sel_metrics = sim.get("selected", {}).get("metrics", {}) if isinstance(sim.get("selected"), dict) else sim.get("metrics", {})
    comp = sim.get("comparisons", {})

    policy = cfg.get("policy", "prefix_affinity")
    kv_gb = float(cfg.get("kv_cache_gb", 64.0))
    num_rep = int(cfg.get("num_replicas", 4))
    hit_pct = float(sel_metrics.get("prefix_hit_rate_pct", 95.9))
    ttft_p95 = float(sel_metrics.get("ttft_p95_ms", 321.6))
    ttft_p99 = float(sel_metrics.get("ttft_p99_ms", 774.5))
    evict_churn = float(sel_metrics.get("eviction_churn_pct", 2.9))
    waste_pct = float(sel_metrics.get("compute_waste_pct", 0.6))

    acc_info = roof.get("accelerator", {})
    acc_name = acc_info.get("name", "NVIDIA H200 SXM")
    ridge = float(acc_info.get("ridge_point", 206.04))
    decode = roof.get("decode", {})
    prefill = roof.get("prefill", {})
    mem = roof.get("memory", {})
    decode_ai = float(decode.get("arithmetic_intensity", 34.0))
    decode_regime = decode.get("regime", "memory_bound")
    kv_read_share = float(decode.get("kv_read_share_pct", 52.0))
    hbm_pressure = float(mem.get("hbm_pressure_pct", 68.0))

    findings = []
    if policy != "prefix_affinity":
        pa_m = comp.get("prefix_affinity", {})
        pa_p95 = float(pa_m.get("ttft_p95_ms", 321.6))
        gain_x = round(ttft_p95 / max(1.0, pa_p95), 2)
        findings.append(
            {
                "severity": "critical",
                "title": f"{policy.replace('_', ' ').title()} destroys multi-turn KV locality",
                "evidence": f"Prefix hit rate dropped to {hit_pct:.1f}% with {waste_pct:.1f}% wasted prefill recompute and p95 TTFT of {ttft_p95:.0f} ms.",
                "action": f"Switch ingress router to Radix-Tree Prefix-Affinity + bounded spillover to cut p95 TTFT by ~{gain_x}x (to ~{pa_p95:.0f} ms) across {num_rep} replicas.",
            }
        )
    if evict_churn > 15.0:
        findings.append(
            {
                "severity": "high",
                "title": "HBM KV-cache thrashing during agent tool pre_gap windows",
                "evidence": f"LRU eviction churn reached {evict_churn:.1f}% at {kv_gb:.0f} GB/replica; long inter-turn tool gaps allow concurrent sessions to evict active radix branches.",
                "action": f"Raise KV budget to >= {max(48, int(kv_gb * 1.5))} GB/replica, enable FP8 KV quantization (2x block capacity), or offload cold radix prefixes to host DRAM/NVMe (LMCache L2 tier).",
            }
        )
    if decode_regime == "memory_bound":
        findings.append(
            {
                "severity": "medium",
                "title": f"Decode kernel is HBM bandwidth-bound on {acc_name}",
                "evidence": f"Decode arithmetic intensity is {decode_ai:.1f} FLOPs/Byte vs hardware ridge point {ridge:.1f} FLOPs/Byte; KV reads consume {kv_read_share:.1f}% of HBM traffic.",
                "action": "Increase continuous-batch concurrency up to HBM headroom limit, apply FP8 KV cache + PagedAttention fused FlashDecoding kernels, and disaggregate prefill/decode pools.",
            }
        )
    if hbm_pressure > 92.0:
        findings.append(
            {
                "severity": "high",
                "title": f"Accelerator HBM saturation ({hbm_pressure:.1f}% used)",
                "evidence": f"Active batch + KV footprint approaches {acc_name} HBM ceiling ({mem.get('hbm_capacity_gb', 141)} GB).",
                "action": "Cap admission batch size or shard KV heads across higher tensor-parallel degree to avoid OOM preemption stalls.",
            }
        )
    if not findings:
        findings.append(
            {
                "severity": "optimal",
                "title": f"Cluster operating near Pareto frontier on {acc_name}",
                "evidence": f"Radix-Tree Prefix-Affinity achieves {hit_pct:.1f}% KV reuse, {ttft_p95:.0f} ms p95 TTFT ({ttft_p99:.0f} ms p99), and only {evict_churn:.1f}% LRU eviction churn.",
                "action": "Next lever: disaggregate prefill/decode replicas and enable speculative decoding to push decode MFU closer to the hardware ridge point.",
            }
        )

    summary = (
        f"Profiled {num_rep}x {acc_name} ({kv_gb:.0f} GB KV/replica, policy={policy}): "
        f"{hit_pct:.1f}% KV prefix hit rate, p95 TTFT {ttft_p95:.0f} ms, p99 TTFT {ttft_p99:.0f} ms, "
        f"eviction churn {evict_churn:.1f}%, prefill {prefill.get('regime', 'compute_bound').replace('_', ' ')} "
        f"and decode {decode_regime.replace('_', ' ')} ({decode_ai:.1f} vs ridge {ridge:.1f} FLOPs/B)."
    )

    return {
        "source": "deterministic_profiler",
        "model_id": "perflens-roofline-engine-v1",
        "summary": summary,
        "findings": findings,
    }


def _invoke_bedrock_diagnosis(context: Dict[str, Any]) -> Dict[str, Any]:
    """Call live Amazon Bedrock `us.amazon.nova-lite-v1:0` with graceful deterministic fallback."""
    baseline = _build_deterministic_diagnosis(context)
    t0 = time.perf_counter()
    try:
        import boto3  # type: ignore
        from botocore.config import Config  # type: ignore

        client = boto3.client(
            "bedrock-runtime",
            region_name=BEDROCK_REGION,
            config=Config(connect_timeout=4, read_timeout=12, retries={"max_attempts": 1}),
        )
        prompt_payload = {
            "scheduler_config": context.get("scheduler", {}).get("config", {}),
            "scheduler_metrics": context.get("scheduler", {}).get("selected", {}).get("metrics", {}),
            "comparisons": context.get("scheduler", {}).get("comparisons", {}),
            "roofline_accelerator": context.get("roofline", {}).get("accelerator", {}),
            "roofline_prefill": context.get("roofline", {}).get("prefill", {}),
            "roofline_decode": context.get("roofline", {}).get("decode", {}),
            "roofline_memory": context.get("roofline", {}).get("memory", {}),
            "question": context.get(
                "question",
                "Diagnose the primary tail-latency and GPU goodput bottleneck and give 3 concrete serving infrastructure tuning steps.",
            ),
        }
        system_prompt = (
            "You are a Staff AI Infrastructure & LLM Serving Performance Engineer (vLLM, SGLang RadixAttention, "
            "LMCache, TPU/GPU Roofline optimization). Analyze the provided real telemetry from "
            "`sammshen/lmcache-agentic-traces` and return ONLY valid JSON with keys: "
            "`summary` (concise 2-sentence engineering diagnosis citing exact numbers) and `findings` "
            "(array of 3 objects, each with `severity` in ['critical','high','medium','optimal'], "
            "`title`, `evidence`, and `action`). Do not wrap in markdown fences."
        )
        resp = client.converse(
            modelId=BEDROCK_MODEL_ID,
            system=[{"text": system_prompt}],
            messages=[
                {
                    "role": "user",
                    "content": [{"text": json.dumps(prompt_payload, separators=(",", ":"))}],
                }
            ],
            inferenceConfig={"maxTokens": 550, "temperature": 0.2},
        )
        text = resp["output"]["message"]["content"][0]["text"].strip()
        # Strip accidental markdown code fences if model emits them
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
        parsed = json.loads(text)
        if isinstance(parsed.get("summary"), str) and isinstance(parsed.get("findings"), list):
            return {
                "source": "amazon_bedrock_live",
                "model_id": BEDROCK_MODEL_ID,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "summary": parsed["summary"],
                "findings": parsed["findings"][:4],
                "usage": resp.get("usage", {}),
            }
    except Exception as exc:
        baseline["fallback_reason"] = f"{type(exc).__name__}: {str(exc)[:140]}"
        baseline["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return baseline


def handle_api_request(
    method: str,
    path: str,
    body_bytes: bytes = b"",
) -> Tuple[int, Dict[str, str], bytes]:
    """Unified router used by both local HTTP server and AWS Lambda Function URL."""
    clean_path = urlparse(path).path.rstrip("/") or "/"
    method_up = method.upper()

    if method_up == "OPTIONS":
        return _json_response(200, {"ok": True})

    if clean_path == "/api/health" and method_up == "GET":
        bundle = load_seed_bundle()
        return _json_response(
            200,
            {
                "status": "ok",
                "service": "perflens-ai-infra",
                "dataset": bundle["dataset"],
                "turns_loaded": len(bundle.get("turns", [])),
                "accelerators": list(ACCELERATORS.keys()),
                "policies": list(VALID_POLICIES),
                "bedrock_model": BEDROCK_MODEL_ID,
            },
        )

    if clean_path == "/api/overview" and method_up == "GET":
        snapshot = load_benchmark_results()
        if snapshot is not None:
            return _json_response(200, snapshot)
        # Fallback dynamic computation if snapshot file isn't present
        bundle = load_seed_bundle()
        sim = simulate_scheduler(num_replicas=4, kv_cache_gb=64.0, policy="prefix_affinity")
        roof = analyze_roofline(accelerator="h200", batch_size=16, seq_len=32768, kv_hit_rate=0.95)
        return _json_response(
            200,
            {
                "dataset": {
                    "name": bundle["dataset"],
                    "dataset_total_turns": bundle["dataset_total_turns"],
                    "shard_file": bundle["shard_file"],
                    "shard_stats": bundle["shard_stats"],
                },
                "accelerators": list_accelerators(),
                "scheduler_benchmarks": [
                    {
                        "id": "h200_4x_64gb",
                        "label": "4x NVIDIA H200 SXM · 64 GB KV/replica",
                        "comparisons": sim["comparisons"],
                        "speedup_vs_round_robin": sim["speedup_vs_round_robin"],
                    }
                ],
                "primary_scenario_detail": {
                    "config": sim["config"],
                    "per_replica": sim["selected"]["per_replica"],
                    "stragglers": sim["selected"]["stragglers"][:8],
                    "timeline": sim["selected"]["timeline"],
                },
                "roofline_matrix": {"h200": roof},
            },
        )

    # Parse JSON body for POST endpoints
    try:
        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        if not isinstance(payload, dict):
            return _json_response(400, {"error": "JSON body must be an object"})
    except Exception as exc:
        return _json_response(400, {"error": f"Invalid JSON body: {exc}"})

    if clean_path == "/api/simulate/scheduler" and method_up == "POST":
        try:
            t0 = time.perf_counter()
            res = simulate_scheduler(
                num_replicas=int(payload.get("num_replicas", 4)),
                kv_cache_gb=float(payload.get("kv_cache_gb", 64.0)),
                policy=str(payload.get("policy", "prefix_affinity")),
                context_scale=float(payload.get("context_scale", 1.0)),
                accelerator=str(payload.get("accelerator", "h200")),
                compare_all=bool(payload.get("compare_all", True)),
            )
            res["runtime_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return _json_response(200, res)
        except ValueError as exc:
            return _json_response(400, {"error": str(exc)})

    if clean_path == "/api/analyze/roofline" and method_up == "POST":
        try:
            res = analyze_roofline(
                accelerator=str(payload.get("accelerator", "h200")),
                batch_size=int(payload.get("batch_size", 16)),
                seq_len=int(payload.get("seq_len", 32768)),
                kv_hit_rate=float(payload.get("kv_hit_rate", 0.92)),
                output_tokens=int(payload.get("output_tokens", 105)),
                pre_gap_ms=float(payload.get("pre_gap_ms", 705.0)),
                queue_ms=float(payload.get("queue_ms", 24.0)),
            )
            return _json_response(200, res)
        except ValueError as exc:
            return _json_response(400, {"error": str(exc)})

    if clean_path == "/api/diagnose/live" and method_up == "POST":
        # Allow callers to pass either precomputed metrics or raw knobs
        context = dict(payload)
        if "scheduler" not in context:
            context["scheduler"] = simulate_scheduler(
                num_replicas=int(payload.get("num_replicas", 4)),
                kv_cache_gb=float(payload.get("kv_cache_gb", 64.0)),
                policy=str(payload.get("policy", "prefix_affinity")),
                context_scale=float(payload.get("context_scale", 1.0)),
                accelerator=str(payload.get("accelerator", "h200")),
                compare_all=True,
            )
        if "roofline" not in context:
            hit_rate = (
                context["scheduler"]["selected"]["metrics"]["prefix_hit_rate_pct"] / 100.0
            )
            context["roofline"] = analyze_roofline(
                accelerator=str(payload.get("accelerator", "h200")),
                batch_size=int(payload.get("batch_size", 16)),
                seq_len=int(payload.get("seq_len", 32768)),
                kv_hit_rate=hit_rate,
            )
        diagnosis = _invoke_bedrock_diagnosis(context)
        return _json_response(200, diagnosis)

    return _json_response(404, {"error": f"Unknown route: {method_up} {clean_path}"})


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """AWS Lambda Function URL / HTTP API v2 entry point."""
    http_ctx = event.get("requestContext", {}).get("http", {})
    method = http_ctx.get("method") or event.get("httpMethod") or "GET"
    path = event.get("rawPath") or event.get("path") or "/"
    raw_body = event.get("body") or ""
    if event.get("isBase64Encoded") and isinstance(raw_body, str):
        body_bytes = base64.b64decode(raw_body)
    elif isinstance(raw_body, str):
        body_bytes = raw_body.encode("utf-8")
    else:
        body_bytes = bytes(raw_body)

    status, headers, body = handle_api_request(method, path, body_bytes)
    return {
        "statusCode": status,
        "headers": headers,
        "body": body.decode("utf-8"),
        "isBase64Encoded": False,
    }


class PerfLensHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # Keep local server logs clean

    def _dispatch_api(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        status, headers, resp_body = handle_api_request(method, self.path, body)
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(resp_body)))
        self.end_headers()
        self.wfile.write(resp_body)

    def do_OPTIONS(self) -> None:
        self._dispatch_api("OPTIONS")

    def do_POST(self) -> None:
        self._dispatch_api("POST")

    def do_GET(self) -> None:
        parsed = urlparse(self.path).path
        if parsed.startswith("/api/"):
            self._dispatch_api("GET")
            return
        # Serve static frontend from web/
        rel = "index.html" if parsed in ("/", "") else parsed.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".svg":
            ctype = "image/svg+xml"
        elif target.suffix == ".excalidraw":
            ctype = "application/json"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_local_server(host: str = "127.0.0.1", port: int = 8787) -> None:
    server = ThreadingHTTPServer((host, port), PerfLensHTTPHandler)
    print(f"PerfLens server listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run_local_server(
        host=os.environ.get("PERFLENS_HOST", "127.0.0.1"),
        port=int(os.environ.get("PERFLENS_PORT", "8787")),
    )
