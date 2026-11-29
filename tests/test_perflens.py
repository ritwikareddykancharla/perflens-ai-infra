"""Unit and integration tests for PerfLens scheduler, roofline analyzer, and API."""
from __future__ import annotations

import json
import unittest

from perflens.roofline import ACCELERATORS, analyze_roofline, get_accelerator
from perflens.scheduler import BLOCK_TOKENS, RadixTreeKVCache, simulate_scheduler
from perflens.server import handle_api_request, lambda_handler
from perflens.traces import load_seed_bundle, load_trace_turns


class TestPerfLensTraces(unittest.TestCase):
    def test_seed_bundle_loaded_and_bounded(self) -> None:
        bundle = load_seed_bundle()
        self.assertEqual(bundle["dataset"], "sammshen/lmcache-agentic-traces")
        self.assertGreaterEqual(len(bundle["turns"]), 1000)
        self.assertGreaterEqual(bundle["shard_stats"]["sessions"], 50)
        self.assertGreater(bundle["shard_stats"]["theoretical_prefix_reuse_pct"], 80.0)

    def test_trace_turns_have_valid_prefix_invariants(self) -> None:
        turns = load_trace_turns()
        self.assertGreater(len(turns), 1000)
        for t in turns[:200]:
            self.assertGreater(t.prompt_tokens, 0)
            self.assertLessEqual(t.shared_prefix_tokens, t.prompt_tokens)
            self.assertGreaterEqual(t.pre_gap_s, 0.0)
            self.assertGreater(t.output_tokens, 0)


class TestRadixTreeKVCache(unittest.TestCase):
    def test_prefix_hit_and_leaf_first_lru_eviction(self) -> None:
        # 8 GB -> ~102 blocks of 256 tokens each
        cache = RadixTreeKVCache(capacity_gb=8.0)
        # Insert session A (10 sys + 50 session = 60 blocks)
        cache.insert_and_touch("sess_a", "sys1", sys_blocks=10, total_blocks=60, now_s=1.0)
        hit, evicted = cache.match_prefix_blocks("sess_a", "sys1", 10, 60, 70)
        self.assertEqual(hit, 60)
        self.assertFalse(evicted)

        # Insert session B (10 sys shared + 60 session = 70 total, 60 new -> 120 blocks > 102)
        evicted_now = cache.insert_and_touch("sess_b", "sys1", sys_blocks=10, total_blocks=70, now_s=2.0)
        self.assertGreater(evicted_now, 0)
        self.assertLessEqual(cache.used_blocks, cache.max_blocks)
        # Shared system root must remain intact (leaf-first LRU evicts cold session A first)
        self.assertEqual(cache.sys_roots["sys1"].num_blocks, 10)
        self.assertIn("sess_a", cache.evicted_sessions)
        hit_b, _ = cache.match_prefix_blocks("sess_b", "sys1", 10, 70, 75)
        self.assertEqual(hit_b, 70)


class TestSchedulerSimulation(unittest.TestCase):
    def test_prefix_affinity_beats_round_robin_on_real_traces(self) -> None:
        res = simulate_scheduler(
            num_replicas=4,
            kv_cache_gb=64.0,
            policy="prefix_affinity",
            context_scale=1.0,
            accelerator="h200",
            compare_all=True,
        )
        rr = res["comparisons"]["round_robin"]
        pa = res["comparisons"]["prefix_affinity"]
        self.assertGreater(pa["prefix_hit_rate_pct"], rr["prefix_hit_rate_pct"] + 15.0)
        self.assertLess(pa["ttft_p95_ms"], rr["ttft_p95_ms"] * 0.4)
        self.assertGreater(pa["gpu_goodput_tok_s"], rr["gpu_goodput_tok_s"])
        self.assertEqual(len(res["selected"]["per_replica"]), 4)
        self.assertGreater(len(res["selected"]["stragglers"]), 0)

    def test_hbm_pressure_increases_eviction_churn(self) -> None:
        tight = simulate_scheduler(
            num_replicas=4, kv_cache_gb=20.0, policy="prefix_affinity", compare_all=False
        )
        ample = simulate_scheduler(
            num_replicas=4, kv_cache_gb=96.0, policy="prefix_affinity", compare_all=False
        )
        self.assertGreater(
            tight["selected"]["metrics"]["eviction_churn_pct"],
            ample["selected"]["metrics"]["eviction_churn_pct"],
        )
        self.assertGreater(
            ample["selected"]["metrics"]["prefix_hit_rate_pct"],
            tight["selected"]["metrics"]["prefix_hit_rate_pct"],
        )

    def test_invalid_policy_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_scheduler(policy="random_invalid")


class TestHardwareRoofline(unittest.TestCase):
    def test_exact_ridge_points_for_all_three_accelerators(self) -> None:
        self.assertAlmostEqual(get_accelerator("h200").ridge_point, 989.0 / 4.8, places=2)
        self.assertAlmostEqual(get_accelerator("tpu_v5p").ridge_point, 459.0 / 2.76, places=2)
        self.assertAlmostEqual(get_accelerator("trainium2").ridge_point, 650.0 / 2.9, places=2)
        self.assertEqual(set(ACCELERATORS.keys()), {"h200", "tpu_v5p", "trainium2"})

    def test_decode_memory_bound_at_small_batch_and_scales_with_batch(self) -> None:
        small = analyze_roofline(accelerator="h200", batch_size=2, seq_len=32768, kv_hit_rate=0.9)
        large = analyze_roofline(accelerator="h200", batch_size=64, seq_len=32768, kv_hit_rate=0.9)
        self.assertEqual(small["decode"]["regime"], "memory_bound")
        self.assertGreater(large["decode"]["arithmetic_intensity"], small["decode"]["arithmetic_intensity"])
        self.assertGreater(large["decode"]["throughput_tok_s"], small["decode"]["throughput_tok_s"])
        self.assertEqual(len(small["comparison"]), 3)
        self.assertEqual(len(small["waterfall"]["stages"]), 4)

    def test_kv_hit_rate_reduces_prefill_ttft(self) -> None:
        cold = analyze_roofline(accelerator="tpu_v5p", batch_size=8, seq_len=32768, kv_hit_rate=0.0)
        warm = analyze_roofline(accelerator="tpu_v5p", batch_size=8, seq_len=32768, kv_hit_rate=0.92)
        self.assertLess(warm["prefill"]["total_ttft_ms"], cold["prefill"]["total_ttft_ms"] * 0.25)
        self.assertGreater(warm["prefill"]["kv_cache_speedup_x"], 4.0)


class TestApiAndLambdaHandler(unittest.TestCase):
    def test_health_and_overview(self) -> None:
        st, _, body = handle_api_request("GET", "/api/health")
        self.assertEqual(st, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["turns_loaded"], 1000)

        st2, _, body2 = handle_api_request("GET", "/api/overview")
        self.assertEqual(st2, 200)
        ov = json.loads(body2)
        self.assertIn("dataset", ov)
        self.assertIn("scheduler_benchmarks", ov)
        self.assertIn("roofline_matrix", ov)

    def test_post_endpoints_and_lambda_v2_envelope(self) -> None:
        ev_sim = {
            "requestContext": {"http": {"method": "POST"}},
            "rawPath": "/api/simulate/scheduler",
            "body": json.dumps({"num_replicas": 4, "kv_cache_gb": 48, "policy": "least_loaded", "context_scale": 1.0}),
        }
        resp = lambda_handler(ev_sim)
        self.assertEqual(resp["statusCode"], 200)
        parsed = json.loads(resp["body"])
        self.assertEqual(parsed["config"]["policy"], "least_loaded")

        ev_roof = {
            "requestContext": {"http": {"method": "POST"}},
            "rawPath": "/api/analyze/roofline",
            "body": json.dumps({"accelerator": "trainium2", "batch_size": 16, "seq_len": 16384, "kv_hit_rate": 0.85}),
        }
        resp_r = lambda_handler(ev_roof)
        self.assertEqual(resp_r["statusCode"], 200)
        parsed_r = json.loads(resp_r["body"])
        self.assertEqual(parsed_r["accelerator"]["id"], "trainium2")

        ev_diag = {
            "requestContext": {"http": {"method": "POST"}},
            "rawPath": "/api/diagnose/live",
            "body": json.dumps({"num_replicas": 4, "kv_cache_gb": 24, "policy": "round_robin", "accelerator": "h200"}),
        }
        resp_d = lambda_handler(ev_diag)
        self.assertEqual(resp_d["statusCode"], 200)
        parsed_d = json.loads(resp_d["body"])
        self.assertIn("summary", parsed_d)
        self.assertGreater(len(parsed_d["findings"]), 0)


if __name__ == "__main__":
    unittest.main()
