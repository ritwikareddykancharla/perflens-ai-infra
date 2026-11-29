#!/usr/bin/env python3
"""Generate authentic hand-drawn Excalidraw (.excalidraw + .svg) architecture board for PerfLens.

Outputs:
  - docs/architecture.svg
  - docs/architecture.excalidraw
  - web/architecture.svg
  - web/architecture.excalidraw
"""
from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


class ExcalidrawBoard:
    def __init__(self, width: int = 1640, height: int = 900, seed: int = 2026) -> None:
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.svg: List[str] = []
        self.elements: List[Dict[str, Any]] = []
        self._seq = 1

    def _nid(self) -> str:
        self._seq += 1
        return f"pl_{self._seq}"

    def _j(self, amp: float = 1.0) -> float:
        return (self.rng.random() - 0.5) * 2.0 * amp

    def _sketch_seg(self, x1: float, y1: float, x2: float, y2: float, rough: float = 0.9) -> str:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        amp = min(1.5, max(0.35, dist * 0.003 * rough))
        out = []
        for p in range(2):
            s = 1.0 if p == 0 else 0.55
            c1x = x1 + dx * 0.33 + self._j(amp * 1.35 * s)
            c1y = y1 + dy * 0.33 + self._j(amp * 1.35 * s)
            c2x = x1 + dx * 0.67 + self._j(amp * 1.35 * s)
            c2y = y1 + dy * 0.67 + self._j(amp * 1.35 * s)
            out.append(
                f"M {x1 + self._j(amp*s):.1f} {y1 + self._j(amp*s):.1f} "
                f"C {c1x:.1f} {c1y:.1f}, {c2x:.1f} {c2y:.1f}, {x2 + self._j(amp*s):.1f} {y2 + self._j(amp*s):.1f}"
            )
        return " ".join(out)

    def zone(self, x: float, y: float, w: float, h: float, label: str, stroke: str, bg: str) -> None:
        self.svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{bg}" fill-opacity="0.52" '
            f'stroke="{stroke}" stroke-width="1.5" stroke-dasharray="8 6"/>'
        )
        self.svg.append(
            f'<text x="{x + 20}" y="{y + 30}" fill="{stroke}" '
            f'font-family="Caveat, Segoe Print, Chalkboard SE, sans-serif" font-size="20" font-weight="700">{esc(label)}</text>'
        )
        self.elements.append(
            {
                "id": self._nid(),
                "type": "rectangle",
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "strokeColor": stroke,
                "backgroundColor": bg,
                "fillStyle": "solid",
                "strokeWidth": 2,
                "strokeStyle": "dashed",
                "roughness": 1,
                "opacity": 60,
                "roundness": {"type": 3},
                "seed": self.rng.randint(1, 99999),
                "version": 1,
                "versionNonce": 1,
                "isDeleted": False,
            }
        )

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        title: str,
        sub1: str = "",
        sub2: str = "",
        pill: str = "",
        stroke: str = "#1e1e1e",
    ) -> None:
        self.svg.append(
            f'<rect x="{x+3}" y="{y+4}" width="{w}" height="{h}" rx="12" fill="#0f172a" fill-opacity="0.045"/>'
        )
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}"/>')

        r = 10.0
        d = " ".join(
            [
                self._sketch_seg(x + r, y, x + w - r, y),
                self._sketch_seg(x + w, y + r, x + w, y + h - r),
                self._sketch_seg(x + w - r, y + h, x + r, y + h),
                self._sketch_seg(x, y + h - r, x, y + r),
                f"M {x:.1f} {y+r:.1f} Q {x:.1f} {y:.1f} {x+r:.1f} {y:.1f}",
                f"M {x+w-r:.1f} {y:.1f} Q {x+w:.1f} {y:.1f} {x+w:.1f} {y+r:.1f}",
                f"M {x+w:.1f} {y+h-r:.1f} Q {x+w:.1f} {y+h:.1f} {x+w-r:.1f} {y+h:.1f}",
                f"M {x+r:.1f} {y+h:.1f} Q {x:.1f} {y+h:.1f} {x:.1f} {y+h-r:.1f}",
            ]
        )
        self.svg.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round"/>'
        )

        cx = x + w / 2.0
        title_y = y + (30 if sub1 else h / 2 + 5)
        self.svg.append(
            f'<text x="{cx:.1f}" y="{title_y:.1f}" text-anchor="middle" fill="#111827" '
            f'font-family="Schibsted Grotesk, Inter, -apple-system, sans-serif" font-size="15.5" font-weight="700">{esc(title)}</text>'
        )
        if sub1:
            self.svg.append(
                f'<text x="{cx:.1f}" y="{y + 52:.1f}" text-anchor="middle" fill="#374151" '
                f'font-family="Geist Mono, JetBrains Mono, Menlo, monospace" font-size="11.5">{esc(sub1)}</text>'
            )
        if sub2:
            self.svg.append(
                f'<text x="{cx:.1f}" y="{y + 70:.1f}" text-anchor="middle" fill="#4b5563" '
                f'font-family="Geist, Inter, sans-serif" font-size="11.5">{esc(sub2)}</text>'
            )
        if pill:
            pw = max(92, len(pill) * 6.8 + 18)
            px = cx - pw / 2.0
            py = y + h - 28
            self.svg.append(
                f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="20" rx="10" '
                f'fill="#ffffff" fill-opacity="0.86" stroke="{stroke}" stroke-width="1" stroke-opacity="0.28"/>'
            )
            self.svg.append(
                f'<text x="{cx:.1f}" y="{py + 13.5:.1f}" text-anchor="middle" fill="#1d2ff5" '
                f'font-family="Geist Mono, JetBrains Mono, monospace" font-size="10.5" font-weight="600">{esc(pill)}</text>'
            )

        box_id = self._nid()
        self.elements.append(
            {
                "id": box_id,
                "type": "rectangle",
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "strokeColor": stroke,
                "backgroundColor": fill,
                "fillStyle": "solid",
                "strokeWidth": 2,
                "strokeStyle": "solid",
                "roughness": 1,
                "opacity": 100,
                "roundness": {"type": 3},
                "seed": self.rng.randint(1, 99999),
                "version": 1,
                "versionNonce": 1,
                "isDeleted": False,
            }
        )
        label_lines = [title] + [l for l in (sub1, sub2, pill) if l]
        self.elements.append(
            {
                "id": self._nid(),
                "type": "text",
                "x": x + 12,
                "y": y + 14,
                "width": w - 24,
                "height": h - 24,
                "text": "\n".join(label_lines),
                "fontSize": 14,
                "fontFamily": 1,
                "textAlign": "center",
                "verticalAlign": "middle",
                "strokeColor": "#111827",
                "backgroundColor": "transparent",
                "fillStyle": "solid",
                "strokeWidth": 1,
                "roughness": 0,
                "opacity": 100,
                "seed": self.rng.randint(1, 99999),
                "version": 1,
                "versionNonce": 1,
                "isDeleted": False,
            }
        )

    def arrow(
        self,
        pts: List[Tuple[float, float]],
        label: str = "",
        color: str = "#1e293b",
        dashed: bool = False,
        label_offset: Tuple[float, float] = (0.0, -10.0),
    ) -> None:
        segs = []
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            segs.append(self._sketch_seg(x1, y1, x2, y2, rough=0.75))
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        self.svg.append(
            f'<path d="{" ".join(segs)}" fill="none" stroke="{color}" stroke-width="1.85" '
            f'stroke-linecap="round"{dash_attr}/>'
        )
        # Hand-drawn open arrowhead
        x_prev, y_prev = pts[-2]
        x_end, y_end = pts[-1]
        ang = math.atan2(y_end - y_prev, x_end - x_prev)
        head = 10.5
        a1 = ang + math.pi * 0.82
        a2 = ang - math.pi * 0.82
        hx1, hy1 = x_end + head * math.cos(a1), y_end + head * math.sin(a1)
        hx2, hy2 = x_end + head * math.cos(a2), y_end + head * math.sin(a2)
        self.svg.append(
            f'<path d="M {hx1:.1f} {hy1:.1f} L {x_end:.1f} {y_end:.1f} L {hx2:.1f} {hy2:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        if label:
            mid_idx = len(pts) // 2
            mx = (pts[mid_idx - 1][0] + pts[mid_idx][0]) / 2.0 + label_offset[0]
            my = (pts[mid_idx - 1][1] + pts[mid_idx][1]) / 2.0 + label_offset[1]
            lw = len(label) * 6.5 + 14
            self.svg.append(
                f'<rect x="{mx - lw/2:.1f}" y="{my - 13:.1f}" width="{lw:.1f}" height="18" rx="6" '
                f'fill="#ffffff" fill-opacity="0.92"/>'
            )
            self.svg.append(
                f'<text x="{mx:.1f}" y="{my:.1f}" text-anchor="middle" fill="{color}" '
                f'font-family="Geist Mono, JetBrains Mono, monospace" font-size="11" font-weight="600">{esc(label)}</text>'
            )

        origin_x, origin_y = pts[0]
        rel_pts = [[px - origin_x, py - origin_y] for px, py in pts]
        self.elements.append(
            {
                "id": self._nid(),
                "type": "arrow",
                "x": origin_x,
                "y": origin_y,
                "width": max(abs(p[0]) for p in rel_pts) or 1,
                "height": max(abs(p[1]) for p in rel_pts) or 1,
                "points": rel_pts,
                "strokeColor": color,
                "backgroundColor": "transparent",
                "fillStyle": "solid",
                "strokeWidth": 2,
                "strokeStyle": "dashed" if dashed else "solid",
                "roughness": 1,
                "opacity": 100,
                "endArrowhead": "arrow",
                "seed": self.rng.randint(1, 99999),
                "version": 1,
                "versionNonce": 1,
                "isDeleted": False,
            }
        )

    def note(self, x: float, y: float, text: str, color: str = "#475569", size: int = 16) -> None:
        self.svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" '
            f'font-family="Caveat, Segoe Print, Chalkboard SE, sans-serif" font-size="{size}" font-weight="700">{esc(text)}</text>'
        )

    def render_svg(self) -> str:
        header = (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f'  <defs>\n'
            f'    <pattern id="plDotGrid" width="24" height="24" patternUnits="userSpaceOnUse">\n'
            f'      <circle cx="1.5" cy="1.5" r="1.05" fill="#cbd5e1" fill-opacity="0.55"/>\n'
            f'    </pattern>\n'
            f'  </defs>\n'
            f'  <rect width="100%" height="100%" fill="#fafbfd"/>\n'
            f'  <rect width="100%" height="100%" fill="url(#plDotGrid)"/>\n'
        )
        footer = "\n</svg>\n"
        return header + "\n  ".join(self.svg) + footer

    def render_excalidraw(self) -> str:
        doc = {
            "type": "excalidraw",
            "version": 2,
            "source": "https://excalidraw.com",
            "elements": self.elements,
            "appState": {"viewBackgroundColor": "#fafbfd", "gridSize": 24},
            "files": {},
        }
        return json.dumps(doc, indent=2)


def build_board() -> ExcalidrawBoard:
    b = ExcalidrawBoard(width=1640, height=900, seed=4096)

    # Top Title Banner
    b.svg.append(
        '<text x="48" y="54" fill="#0f172a" font-family="Schibsted Grotesk, Inter, sans-serif" '
        'font-size="28" font-weight="700">PerfLens — Multi-Turn KV-Cache Prefix Scheduler &amp; Hardware Roofline Architecture</text>'
    )
    b.svg.append(
        '<text x="48" y="80" fill="#475569" font-family="Geist Mono, JetBrains Mono, monospace" '
        'font-size="13">Real Traces: sammshen/lmcache-agentic-traces (4,976 Shard 0 turns · 125.3M prompt tok · 96.5% prefix overlap)  |  Serverless AWS ($0/mo idle)</text>'
    )

    # Zone 1: Left — Real Trace Ingestion Pipeline
    b.zone(44, 114, 336, 736, "1. Real Agentic Trace Ingestion", "#2563eb", "#eff6ff")

    b.box(
        72, 168, 280, 128, "#dbeafe",
        "HF Agentic Trace Corpus",
        "sammshen/lmcache-agentic-traces",
        "24,880 turns · Shard 0 = 4,976 turns",
        pill="118 SWE-bench sessions",
    )
    b.box(
        72, 362, 280, 128, "#e0e7ff",
        "DuckDB + PyArrow Extractor",
        "Exact byte-level LCP prefix match",
        "256-tok KV block hashing + pre_gap",
        pill="96.51% shareable prefix",
    )
    b.box(
        72, 556, 280, 124, "#ede9fe",
        "Compact Prefix Seed",
        "perflens/data/hf_lambda_seed.json.gz",
        "All 4,976 turns + session metadata",
        pill="72.8 KB gzipped",
    )
    b.box(
        72, 728, 280, 92, "#f1f5f9",
        "Reproducible Benchmarks",
        "benchmarks/latest_results.json",
        "5 cluster configs · H200 / TPU / Trn2",
    )

    b.arrow([(212, 296), (212, 362)], "Shard 0 Parquet", color="#1d4ed8", label_offset=(64, 0))
    b.arrow([(212, 490), (212, 556)], "LCP + pre_gap", color="#4338ca", label_offset=(58, 0))
    b.arrow([(212, 680), (212, 728)], "", color="#6d28d9")

    # Zone 2: Center-Top — Multi-Replica KV-Cache Prefix Scheduler
    b.zone(420, 114, 770, 412, "2. Multi-Replica KV-Cache Prefix Scheduler & Leaf-First LRU Eviction", "#0f766e", "#f0fdfa")

    b.box(
        450, 168, 300, 140, "#ccfbf1",
        "Global Radix Prefix Router",
        "Round-Robin vs Least-Loaded vs",
        "Prefix-Affinity + Bounded Spillover",
        pill="est_ttft = queue + prefill",
    )
    b.box(
        450, 356, 300, 136, "#fef3c7",
        "Closed-Loop Event Engine",
        "Real inter-turn tool pre_gap replay",
        "Continuous batching (24 slots/GPU)",
        pill="p50 pre_gap = 0.705s",
    )

    # Replica Pool on right side of Zone 2
    b.box(
        826, 164, 334, 96, "#dcfce7",
        "Replica GPU-0 · RadixTree HBM",
        "256-tok blocks · Leaf-first LRU",
        "Shared system root + session branches",
        pill="95.9% KV Hit",
    )
    b.box(
        826, 276, 334, 96, "#dcfce7",
        "Replica GPU-1..N · RadixTree HBM",
        "Bounded HBM cap (8–256 GB/replica)",
        "Eviction churn telemetry on pressure",
        pill="9.73x lower p95 TTFT",
    )
    b.box(
        826, 390, 334, 102, "#fee2e2",
        "p99 Straggler Flamegraph",
        "Queue + Prefill Recompute + Decode",
        "Flags LRU evictions across pre_gap",
        pill="1.53x GPU Goodput",
    )

    b.arrow([(352, 616), (398, 616), (398, 238), (450, 238)], "Turns", color="#0f766e", label_offset=(-20, -14))
    b.arrow([(600, 308), (600, 356)], "dispatch", color="#0f766e", label_offset=(42, 0))
    b.arrow([(750, 212), (826, 212)], "affinity", color="#15803d", label_offset=(0, -12))
    b.arrow([(750, 260), (790, 260), (790, 324), (826, 324)], "spillover", color="#b45309", dashed=True, label_offset=(14, 16))
    b.arrow([(750, 440), (826, 440)], "waterfall", color="#b91c1c", label_offset=(0, -12))

    # Zone 3: Center-Bottom — Hardware Roofline & Kernel Bottleneck Profiler
    b.zone(420, 554, 770, 296, "3. Hardware Roofline & Kernel Bottleneck Analyzer (70B BF16 GQA, TP=4)", "#7c3aed", "#f5f3ff")

    b.box(
        450, 608, 216, 114, "#e0e7ff",
        "NVIDIA H200 SXM",
        "989 TF · 4.8 TB/s HBM3e",
        "Ridge: 206.0 FLOPs/B",
        pill="141 GB HBM3e",
    )
    b.box(
        686, 608, 216, 114, "#ede9fe",
        "Google TPU v5p",
        "459 TF · 2.76 TB/s HBM",
        "Ridge: 166.3 FLOPs/B",
        pill="95 GB · 4800G ICI",
    )
    b.box(
        922, 608, 238, 114, "#fce7f3",
        "AWS Trainium2",
        "650 TF · 2.9 TB/s HBM",
        "Ridge: 224.1 FLOPs/B",
        pill="96 GB · NeuronLink",
    )
    b.box(
        450, 742, 710, 84, "#ffffff",
        "Prefill vs Decode Operating Points  ·  Batch-Size Sweep  ·  Memory-Bound vs Compute-Bound",
        "AI_prefill vs AI_decode  |  HBM KV Footprint Check  |  TP Collective AllReduce Overhead",
    )

    b.arrow([(558, 722), (558, 742)], "", color="#6d28d9")
    b.arrow([(794, 722), (794, 742)], "", color="#6d28d9")
    b.arrow([(1040, 722), (1040, 742)], "", color="#6d28d9")

    # Zone 4: Right — Serverless CloudFront + Lambda + Bedrock Delivery
    b.zone(1230, 114, 366, 736, "4. Serverless Delivery ($0/mo Idle)", "#1d2ff5", "#eef2ff")

    b.box(
        1258, 168, 310, 128, "#ffffff",
        "CloudFront Edge + OAC",
        "Global HTTPS distribution",
        "/ -> Private S3  |  /api/* -> Lambda",
        pill="Static + Dynamic Split",
    )
    b.box(
        1258, 344, 310, 128, "#dbeafe",
        "Private S3 Editorial UI",
        "web/index.html + architecture.svg",
        "Interactive Roofline + KV Heatmap",
        pill="URL Hash State",
    )
    b.box(
        1258, 520, 310, 134, "#fef3c7",
        "AWS Lambda API Origin",
        "/api/overview  /api/simulate/scheduler",
        "/api/analyze/roofline  /api/diagnose/live",
        pill="~65ms live replay",
    )
    b.box(
        1258, 704, 310, 118, "#dcfce7",
        "Amazon Bedrock Nova Lite",
        "us.amazon.nova-lite-v1:0",
        "Root-cause perf tuning + fallback",
        pill="On-Demand Inference",
    )

    b.arrow([(1413, 296), (1413, 344)], "OAC SigV4", color="#1d2ff5", label_offset=(54, 0))
    b.arrow([(1413, 472), (1413, 520)], "POST /api/*", color="#b45309", label_offset=(56, 0))
    b.arrow([(1413, 654), (1413, 704)], "Converse API", color="#15803d", label_offset=(60, 0))

    # Connect Center engines to Lambda API cleanly
    b.arrow([(1190, 324), (1214, 324), (1214, 568), (1258, 568)], "", color="#0f766e")
    b.arrow([(1190, 780), (1214, 780), (1214, 608), (1258, 608)], "", color="#7c3aed")

    b.note(48, 882, "PerfLens Engineering Blueprint · Pan / Zoom or export .excalidraw to edit in Excalidraw", color="#64748b", size=16)
    return b


def main() -> None:
    board = build_board()
    svg_text = board.render_svg()
    ex_text = board.render_excalidraw()

    # Validate XML strictly before writing
    ET.fromstring(svg_text)

    for folder in (ROOT / "docs", ROOT / "web"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "architecture.svg").write_text(svg_text, encoding="utf-8")
        (folder / "architecture.excalidraw").write_text(ex_text, encoding="utf-8")
        print(f"[OK] Wrote {folder / 'architecture.svg'} ({len(svg_text):,} bytes)")
        print(f"[OK] Wrote {folder / 'architecture.excalidraw'} ({len(ex_text):,} bytes)")


if __name__ == "__main__":
    main()
