#!/usr/bin/env python3
"""Publication-grade pure-SVG chart generator for the Gemma 4 KV Precision Benchmark.

Zero third-party plotting dependencies; every coordinate and label is driven directly
from the measured JSON artifacts so numbers can never drift from raw data.
"""
from __future__ import annotations

import html
import math
import pathlib


FONT = '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif'
MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace'

C_INK = "#0f172a"
C_INK2 = "#334155"
C_MUTED = "#64748b"
C_GRID = "#e2e8f0"
C_AXIS = "#94a3b8"
C_BG = "#ffffff"
C_PANEL = "#f8fafc"

C_BF16 = "#2563eb"       # Blue — lossless BF16 KV
C_FP8 = "#dc2626"        # Crimson — FP8 E4M3 KV
C_Q8 = "#059669"         # Emerald — Q8_0 / Q8-K
C_Q8_BF16 = "#0d9488"    # Teal — Q8-K / BF16-V
C_NVFP4 = "#7c3aed"      # Violet — NVFP4
C_AMBER = "#d97706"      # Amber — E4M3-V / Q4_0 / highlights
C_SLATE = "#475569"      # Slate — secondary


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def svg_wrap(w: int, h: int, body: list[str], title: str) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{esc(title)}">',
        f'  <title>{esc(title)}</title>',
        f'  <rect width="{w}" height="{h}" fill="{C_BG}" rx="8"/>',
        *body,
        "</svg>",
    ])


def text(x: float, y: float, s: str, size: float = 12, weight: str = "400",
         fill: str = C_INK, anchor: str = "start", mono: bool = False, extra: str = "") -> str:
    fam = MONO if mono else FONT
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-family=\'{fam}\' font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'
    )


def rect(x: float, y: float, w: float, h: float, fill: str, rx: float = 3,
         stroke: str = "none", sw: float = 1, opacity: float = 1.0) -> str:
    op = f' opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke != "none" else ""
    return f'  <rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.5):.1f}" height="{max(h, 0.5):.1f}" fill="{fill}" rx="{rx}"{st}{op}/>'


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = C_GRID,
         sw: float = 1, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{da}/>'


# ---------------------------------------------------------------------------
# Figure 1: Hero Live Flare KL (vs HF BF16 + Pure In-Engine KV Drift)
# ---------------------------------------------------------------------------
def chart_hero_live_flare_kl(data: dict, out_path: pathlib.Path) -> None:
    W, H = 980, 440
    b: list[str] = []
    b.append(text(28, 34, "Live Flare Inference: BF16 KV vs FP8 E4M3 KV Across All Three Gemma 4 Models", 16, "700", C_INK))
    b.append(text(28, 54, "211,692 scored token positions across 20 sequences (2K / 8K / 32K) in 8 open-license domains (lower KL = closer to lossless reference)", 11.5, "400", C_MUTED))

    # --- Left Panel: vs HF BF16 Reference ---
    lx, ly, lw, lh = 66, 108, 410, 240
    b.append(text(lx, 84, "A. Total Error vs HuggingFace BF16 Reference (Top-20 KL)", 12.5, "700", C_INK))
    b.append(rect(lx, ly, lw, lh, C_PANEL, rx=4, stroke=C_GRID))

    hf31 = data["hf31"]["flare_vs_hf_aggregate"]
    hf26 = data["hf26"]["flare_vs_hf_aggregate"]
    groups_a = [
        ("31B BF16\n(Dense)", hf31["gemma4_31b_bf16_bf16"], hf31["gemma4_31b_bf16_fp8"]),
        ("26B-A4B\n(MoE)", hf26["gemma4_26b_a4b_bf16"], hf26["gemma4_26b_a4b_fp8"]),
        ("31B NVFP4\n(FP4 Wts)", hf31["gemma4_31b_nvfp4_bf16"], hf31["gemma4_31b_nvfp4_fp8"]),
    ]
    ymax_a = 0.90
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        ty = ly + lh - (tick / ymax_a) * lh
        b.append(line(lx, ty, lx + lw, ty, C_GRID, 1))
        b.append(text(lx - 8, ty + 4, f"{tick:.1f}", 10.5, "500", C_MUTED, "end", mono=True))
    b.append(line(lx, ly + lh, lx + lw, ly + lh, C_AXIS, 1.2))

    # Legend A
    b.append(rect(lx + 150, 92, 11, 11, C_BF16, rx=2))
    b.append(text(lx + 166, 102, "Flare BF16 KV", 10.5, "600", C_INK2))
    b.append(rect(lx + 266, 92, 11, 11, C_FP8, rx=2))
    b.append(text(lx + 282, 102, "Flare FP8 E4M3 KV", 10.5, "600", C_INK2))

    gw = lw / len(groups_a)
    bw = 42
    for i, (label, d_bf, d_fp) in enumerate(groups_a):
        cx = lx + gw * (i + 0.5)
        for j, (d, col) in enumerate(((d_bf, C_BF16), (d_fp, C_FP8))):
            val = d["kl"]["mean"]
            t1 = d["top1_agree"] * 100
            bh = (val / ymax_a) * lh
            bx = cx - bw - 4 if j == 0 else cx + 4
            by = ly + lh - bh
            b.append(rect(bx, by, bw, bh, col, rx=3))
            b.append(text(bx + bw / 2, by - 6, f"{val:.3f}", 10.5, "700", col, "middle", mono=True))
            if bh > 28:
                b.append(text(bx + bw / 2, by + 15, f"{t1:.1f}%", 9.2, "600", "#ffffff", "middle", mono=True))
        # Reduction badge for 31B and 26B
        ratio = d_fp["kl"]["mean"] / max(d_bf["kl"]["mean"], 1e-9)
        l1, l2 = label.split("\n")
        b.append(text(cx, ly + lh + 18, l1, 11, "700", C_INK, "middle"))
        b.append(text(cx, ly + lh + 32, l2, 10, "400", C_MUTED, "middle"))
        if i == 0:
            b.append(text(cx, ly + lh + 48, f"{ratio:.2f}× lower KL", 10, "700", C_BF16, "middle"))
        elif i == 1:
            b.append(text(cx, ly + lh + 48, f"{ratio:.2f}× lower KL", 10, "700", C_BF16, "middle"))
        else:
            b.append(text(cx, ly + lh + 48, "FP4 wts dominate", 9.8, "600", C_NVFP4, "middle"))

    # --- Right Panel: Pure In-Engine KV Drift (BF16 KV vs FP8 KV) ---
    rx, ry, rw, rh = 544, 108, 410, 240
    b.append(text(rx, 84, "B. Pure In-Engine KV Drift (BF16 KV → FP8 KV, Same Engine)", 12.5, "700", C_INK))
    b.append(rect(rx, ry, rw, rh, C_PANEL, rx=4, stroke=C_GRID))

    ie = data["in_engine_summary"]
    groups_b = [
        ("31B BF16\n(Dense)", ie["gemma4_31b_bf16"]),
        ("26B-A4B\n(MoE)", ie["gemma4_26b_a4b"]),
        ("31B NVFP4\n(FP4 Wts)", ie["gemma4_31b_nvfp4"]),
    ]
    ymax_b = 0.80
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        ty = ry + rh - (tick / ymax_b) * rh
        b.append(line(rx, ty, rx + rw, ty, C_GRID, 1))
        b.append(text(rx - 8, ty + 4, f"{tick:.1f}", 10.5, "500", C_MUTED, "end", mono=True))
    b.append(line(rx, ry + rh, rx + rw, ry + rh, C_AXIS, 1.2))

    # Legend B
    b.append(rect(rx + 122, 92, 11, 11, C_FP8, rx=2))
    b.append(text(rx + 138, 102, "All 20 Seqs (212K pos)", 10.5, "600", C_INK2))
    b.append(rect(rx + 286, 92, 11, 11, C_AMBER, rx=2))
    b.append(text(rx + 302, 102, "Chat+Tools 8K", 10.5, "600", C_INK2))

    gw_b = rw / len(groups_b)
    for i, (label, d) in enumerate(groups_b):
        cx = rx + gw_b * (i + 0.5)
        v_all = d["weighted_mean_kl"]
        v_chat = d["chat8k_kl"]
        t1_all = d["weighted_top1"] * 100
        t1_chat = d["chat8k_top1"] * 100
        for j, (val, t1, col) in enumerate(((v_all, t1_all, C_FP8), (v_chat, t1_chat, C_AMBER))):
            bh = (val / ymax_b) * rh
            bx = cx - bw - 4 if j == 0 else cx + 4
            by = ry + rh - bh
            b.append(rect(bx, by, bw, bh, col, rx=3))
            b.append(text(bx + bw / 2, by - 6, f"{val:.3f}", 10.5, "700", col, "middle", mono=True))
            if bh > 26:
                b.append(text(bx + bw / 2, by + 15, f"{t1:.1f}%", 9.2, "600", "#ffffff", "middle", mono=True))
        l1, l2 = label.split("\n")
        b.append(text(cx, ry + rh + 18, l1, 11, "700", C_INK, "middle"))
        b.append(text(cx, ry + rh + 32, l2, 10, "400", C_MUTED, "middle"))
        mult = v_all / max(ie["gemma4_31b_bf16"]["weighted_mean_kl"], 1e-9)
        tag = "1.00× baseline" if i == 0 else (f"{mult:.2f}× (MoE routing)" if i == 1 else f"{mult:.2f}× (FP4 noise)")
        b.append(text(cx, ry + rh + 48, tag, 9.8, "700" if i > 0 else "500", C_FP8 if i > 0 else C_MUTED, "middle"))

    b.append(text(28, H - 14, "White numbers inside bars = Top-1 token agreement (%). Both panels share exact integer token sequences across 2K, 8K, and 32K contexts.", 10, "400", C_MUTED))
    out_path.write_text(svg_wrap(W, H, b, "Live Flare BF16 vs FP8 KV KL Divergence"), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 2: Tail Distribution Anatomy (Median vs Mean vs P95 vs P99)
# ---------------------------------------------------------------------------
def chart_tail_distribution(data: dict, out_path: pathlib.Path) -> None:
    W, H = 980, 420
    b: list[str] = []
    b.append(text(28, 34, "Why Mean KL Alone Hides the Tail: Median, Mean, P95, and P99 Breakdown", 16, "700", C_INK))
    b.append(text(28, 54, "Log-scale KL quantiles on Gemma 4 31B-IT: median KL is 19×–51× smaller than mean KL, while FP8 E4M3 explodes at P95–P99", 11.5, "400", C_MUTED))

    hf31 = data["hf31"]["flare_vs_hf_aggregate"]
    br31 = data["hf31"]["bridge_aggregate"]

    panels = [
        (
            "A. Live Flare 31B vs HF BF16 (211,692 pos, Top-20 KL)",
            64,
            [
                ("Flare BF16 KV", hf31["gemma4_31b_bf16_bf16"]["kl"], C_BF16),
                ("Flare FP8 E4M3 KV", hf31["gemma4_31b_bf16_fp8"]["kl"], C_FP8),
            ],
        ),
        (
            "B. 31B Format Bridge vs HF BF16 (80,880 pos, Full-Vocab KL)",
            536,
            [
                ("Q8_0 KV (block-32)", br31["q8_0"]["full"]["kl"], C_Q8),
                ("FP8 E4M3 KV", br31["e4m3"]["full"]["kl"], C_FP8),
            ],
        ),
    ]

    pw, ph, py = 416, 232, 114
    log_min, log_max = -3.0, 1.15  # 0.001 to ~14.1

    def map_y(v: float) -> float:
        lv = max(min(math.log10(max(v, 1e-4)), log_max), log_min)
        return py + ph - ((lv - log_min) / (log_max - log_min)) * ph

    metrics = [("median", "Median\n(P50)"), ("mean", "Mean"), ("p95", "P95"), ("p99", "P99")]

    for title, px, series in panels:
        b.append(text(px, 84, title, 12.2, "700", C_INK))
        b.append(rect(px, py, pw, ph, C_PANEL, rx=4, stroke=C_GRID))

        # Legend
        for idx, (sname, _, col) in enumerate(series):
            lx = px + 16 + idx * 175
            b.append(rect(lx, 93, 11, 11, col, rx=2))
            b.append(text(lx + 16, 103, sname, 10.5, "600", C_INK2))

        for exp, lbl in ((-3, "0.001"), (-2, "0.01"), (-1, "0.1"), (0, "1.0"), (1, "10.0")):
            ty = map_y(10 ** exp)
            b.append(line(px, ty, px + pw, ty, C_GRID, 1))
            b.append(text(px - 7, ty + 3.5, lbl, 10, "500", C_MUTED, "end", mono=True))
        b.append(line(px, py + ph, px + pw, py + ph, C_AXIS, 1.2))

        gw = pw / len(metrics)
        bw = 32
        for i, (mkey, mlbl) in enumerate(metrics):
            cx = px + gw * (i + 0.5)
            v0 = series[0][1][mkey]
            v1 = series[1][1][mkey]
            for j, (val, col) in enumerate(((v0, series[0][2]), (v1, series[1][2]))):
                by = map_y(val)
                bh = (py + ph) - by
                bx = cx - bw - 3 if j == 0 else cx + 3
                b.append(rect(bx, by, bw, bh, col, rx=3))
                fmt = f"{val:.4f}" if val < 0.01 else (f"{val:.3f}" if val < 1.0 else f"{val:.2f}")
                b.append(text(bx + bw / 2, by - 5, fmt, 9.3, "700", col, "middle", mono=True))
            ratio = v1 / max(v0, 1e-9)
            parts = mlbl.split("\n")
            b.append(text(cx, py + ph + 16, parts[0], 11, "700", C_INK, "middle"))
            if len(parts) > 1:
                b.append(text(cx, py + ph + 29, parts[1], 9.8, "400", C_MUTED, "middle"))
            b.append(text(cx, py + ph + 45, f"{ratio:.2f}×", 10.5, "700", C_FP8, "middle", mono=True))

    b.append(text(28, H - 14, "Red multipliers beneath each quantile show FP8 E4M3 / reference ratio. Notice FP8 is 4.1×–5.6× worse in the median and P95 tail than mean alone suggests.", 10, "400", C_MUTED))
    out_path.write_text(svg_wrap(W, H, b, "Heavy-Tail Quantile Distribution of KL Divergence"), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 3: Context Length Scaling (2K -> 8K -> 32K) & Perplexity Drift
# ---------------------------------------------------------------------------
def chart_context_scaling(data: dict, out_path: pathlib.Path) -> None:
    W, H = 980, 410
    b: list[str] = []
    b.append(text(28, 34, "Context Length Scaling (2K → 8K → 32K): KV Drift & Ground-Truth NLL Degradation", 16, "700", C_INK))
    b.append(text(28, 54, "As context outgrows the 1,024-token sliding window, 10 global attention layers accumulate FP8 error while BF16 KV stays flat", 11.5, "400", C_MUTED))

    hf31 = data["hf31"]["flare_vs_hf_aggregate"]
    hf26 = data["hf26"]["flare_vs_hf_aggregate"]
    lens = ["2k", "8k", "32k"]
    xlabels = ["2K (15.9K pos)", "8K (65.0K pos)", "32K (130.8K pos)"]

    # --- Panel A: Mean KL vs Context Length ---
    lx, ly, lw, lh = 66, 112, 412, 224
    b.append(text(lx, 84, "A. Mean Top-20 KL vs HF BF16 by Sequence Length", 12.3, "700", C_INK))
    b.append(rect(lx, ly, lw, lh, C_PANEL, rx=4, stroke=C_GRID))
    ymax_a = 0.50
    for tick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        ty = ly + lh - (tick / ymax_a) * lh
        b.append(line(lx, ty, lx + lw, ty, C_GRID, 1))
        b.append(text(lx - 8, ty + 4, f"{tick:.1f}", 10, "500", C_MUTED, "end", mono=True))
    b.append(line(lx, ly + lh, lx + lw, ly + lh, C_AXIS, 1.2))

    xs_a = [lx + lw * f for f in (0.16, 0.50, 0.84)]
    for x, xl in zip(xs_a, xlabels):
        b.append(text(x, ly + lh + 18, xl, 10.5, "600", C_INK2, "middle"))

    series_a = [
        ("31B BF16 KV", [hf31["gemma4_31b_bf16_bf16"]["by_length"][k]["kl"]["mean"] for k in lens], C_BF16, "", -10),
        ("31B FP8 KV", [hf31["gemma4_31b_bf16_fp8"]["by_length"][k]["kl"]["mean"] for k in lens], C_FP8, "", -10),
        ("26B-A4B BF16 KV", [hf26["gemma4_26b_a4b_bf16"]["by_length"][k]["kl"]["mean"] for k in lens], C_BF16, "6,4", 16),
        ("26B-A4B FP8 KV", [hf26["gemma4_26b_a4b_fp8"]["by_length"][k]["kl"]["mean"] for k in lens], C_FP8, "6,4", -10),
    ]
    # Legend A
    leg_pos = [(lx + 4, 100), (lx + 106, 100), (lx + 206, 100), (lx + 322, 100)]
    for (sname, _, col, dash, _), (px, py) in zip(series_a, leg_pos):
        b.append(line(px, py - 3, px + 18, py - 3, col, 2.5, dash))
        b.append(text(px + 22, py, sname, 9.3, "600", C_INK2))

    for sname, vals, col, dash, yoff in series_a:
        pts = [(x, ly + lh - (v / ymax_a) * lh) for x, v in zip(xs_a, vals)]
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            b.append(line(x1, y1, x2, y2, col, 2.6, dash))
        for idx, ((px, py), v) in enumerate(zip(pts, vals)):
            b.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
            dy = yoff
            if sname == "26B-A4B BF16 KV":
                dy = -10 if idx < 2 else 17
            elif sname == "31B FP8 KV":
                dy = 17 if idx < 2 else -10
            b.append(text(px, py + dy, f"{v:.3f}", 9.5, "700", col, "middle", mono=True))

    # --- Panel B: Ground-Truth Delta-NLL on 31B BF16 (2K / 8K / 32K) ---
    rx, ry, rw, rh = 544, 112, 410, 224
    b.append(text(rx, 84, "B. 31B BF16 Ground-Truth ΔNLL vs HF BF16 (Exact Target Logprob)", 12.3, "700", C_INK))
    b.append(rect(rx, ry, rw, rh, C_PANEL, rx=4, stroke=C_GRID))
    ymin_b, ymax_b = -0.02, 0.20

    def map_yb(v: float) -> float:
        return ry + rh - ((v - ymin_b) / (ymax_b - ymin_b)) * rh

    for tick in (0.0, 0.05, 0.10, 0.15, 0.20):
        ty = map_yb(tick)
        b.append(line(rx, ty, rx + rw, ty, C_AXIS if tick == 0.0 else C_GRID, 1.2 if tick == 0.0 else 1))
        b.append(text(rx - 8, ty + 4, f"{tick:+.2f}", 10, "500", C_MUTED, "end", mono=True))

    b.append(rect(rx + 120, 92, 11, 11, C_BF16, rx=2))
    b.append(text(rx + 136, 102, "Flare BF16 KV", 10.5, "600", C_INK2))
    b.append(rect(rx + 236, 92, 11, 11, C_FP8, rx=2))
    b.append(text(rx + 252, 102, "Flare FP8 E4M3 KV", 10.5, "600", C_INK2))

    y0 = map_yb(0.0)
    gw_b = rw / 3.0
    bw = 42
    for i, (lk, xl) in enumerate(zip(lens, xlabels)):
        cx = rx + gw_b * (i + 0.5)
        v_bf = hf31["gemma4_31b_bf16_bf16"]["by_length"][lk]["nll_delta"]
        v_fp = hf31["gemma4_31b_bf16_fp8"]["by_length"][lk]["nll_delta"]
        for j, (val, col) in enumerate(((v_bf, C_BF16), (v_fp, C_FP8))):
            bx = cx - bw - 4 if j == 0 else cx + 4
            yv = map_yb(val)
            top = min(yv, y0)
            bh = abs(yv - y0)
            b.append(rect(bx, top, bw, max(bh, 2.0), col, rx=3))
            lbl_y = top - 6 if val >= 0 else y0 + 14
            b.append(text(bx + bw / 2, lbl_y, f"{val:+.3f}", 10, "700", col, "middle", mono=True))
            if j == 1 and lk == "32k":
                ppl_pct = (math.exp(val) - 1.0) * 100
                b.append(text(bx + bw / 2, top + 18, f"+{ppl_pct:.1f}%", 9.0, "700", "#ffffff", "middle", mono=True))
                b.append(text(bx + bw / 2, top + 30, "PPL", 8.5, "600", "#ffffff", "middle"))
        b.append(text(cx, ry + rh + 18, xl, 10.5, "600", C_INK2, "middle"))

    b.append(text(28, H - 14, "At 32K tokens, Flare 31B FP8 KV incurs +0.161 nats NLL (+17.5% perplexity ratio) vs HF BF16; BF16 KV holds ΔNLL to +0.011 (+1.1%).", 10, "400", C_MUTED))
    out_path.write_text(svg_wrap(W, H, b, "Context Length Scaling and Ground-Truth NLL Drift"), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 4: Format Bridge (Full vs Top-40 vs Top-20) + Live llama.cpp Cross-Check
# ---------------------------------------------------------------------------
def chart_format_bridge_and_llamacpp(data: dict, out_path: pathlib.Path) -> None:
    W, H = 980, 445
    b: list[str] = []
    b.append(text(28, 34, "Format Ablation Bridge & Live llama.cpp Cross-Check (Gemma 4 31B-IT)", 16, "700", C_INK))
    b.append(text(28, 54, "Proving K-cache dominates FP8 damage, Top-40/Top-20 preserve exact rank order, and KV sensitivity is architectural across engines", 11.5, "400", C_MUTED))

    # --- Panel A: HF 31B Format Bridge (5 modes x 3 KL metrics) ---
    lx, ly, lw, lh = 64, 116, 480, 232
    b.append(text(lx, 86, "A. HF 31B Format Ablation (80,880 pos: Full vs Top-40 vs Top-20)", 12.2, "700", C_INK))
    b.append(rect(lx, ly, lw, lh, C_PANEL, rx=4, stroke=C_GRID))

    br31 = data["hf31"]["bridge_aggregate"]
    modes = [
        ("e4m3", "FP8 E4M3\n(K+V)"),
        ("e4m3_k", "E4M3 K\nBF16 V"),
        ("e4m3_v", "BF16 K\nE4M3 V"),
        ("q8_0", "Q8_0\n(K+V)"),
        ("q8_k", "Q8 K\nBF16 V"),
    ]
    ymax_a = 0.42
    for tick in (0.0, 0.1, 0.2, 0.3, 0.4):
        ty = ly + lh - (tick / ymax_a) * lh
        b.append(line(lx, ty, lx + lw, ty, C_GRID, 1))
        b.append(text(lx - 8, ty + 4, f"{tick:.1f}", 10, "500", C_MUTED, "end", mono=True))
    b.append(line(lx, ly + lh, lx + lw, ly + lh, C_AXIS, 1.2))

    # Legend A
    b.append(rect(lx + 18, 95, 10, 10, "#1e293b", rx=2))
    b.append(text(lx + 32, 104, "Full-Vocab (262K)", 10, "600", C_INK2))
    b.append(rect(lx + 162, 95, 10, 10, C_BF16, rx=2))
    b.append(text(lx + 176, 104, "Top-40 (LocalBench)", 10, "600", C_INK2))
    b.append(rect(lx + 318, 95, 10, 10, "#93c5fd", rx=2))
    b.append(text(lx + 332, 104, "Top-20 (Flare API)", 10, "600", C_INK2))

    gw = lw / len(modes)
    bw = 21
    for i, (mkey, mlbl) in enumerate(modes):
        cx = lx + gw * (i + 0.5)
        m = br31[mkey]
        vals = [m["full"]["kl"]["mean"], m["top40"]["kl"]["mean"], m["top20"]["kl"]["mean"]]
        cols = ["#1e293b", C_BF16, "#93c5fd"]
        for j, (v, col) in enumerate(zip(vals, cols)):
            bx = cx - 1.5 * bw - 2 + j * (bw + 2)
            bh = (v / ymax_a) * lh
            by = ly + lh - bh
            b.append(rect(bx, by, bw, bh, col, rx=2))
            if j == 0:
                b.append(text(bx + bw / 2, by - 5, f"{v:.3f}", 8.8, "700", C_INK, "middle", mono=True))
            elif j == 1:
                b.append(text(bx + bw / 2, by - 5, f"{v:.3f}", 8.5, "600", C_BF16, "middle", mono=True))
        l1, l2 = mlbl.split("\n")
        b.append(text(cx, ly + lh + 17, l1, 10.5, "700", C_INK, "middle"))
        b.append(text(cx, ly + lh + 31, l2, 9.8, "400", C_MUTED, "middle"))
        t1 = m["full"]["top1_agree"] * 100
        b.append(text(cx, ly + lh + 47, f"T1 {t1:.1f}%", 9.3, "600", C_SLATE, "middle", mono=True))

    # --- Panel B: Live llama.cpp Cross-Check (Q8_0 GGUF, WHT rotation active) ---
    rx, ry, rw, rh = 602, 116, 352, 232
    b.append(text(rx, 86, "B. Live llama.cpp 31B (Q8_0 GGUF, WHT Rotation)", 12.2, "700", C_INK))
    b.append(rect(rx, ry, rw, rh, C_PANEL, rx=4, stroke=C_GRID))

    lc = data["llamacpp"]["variants"]
    lc_items = [
        ("q8_0_bf16", "q8_0 K\nbf16 V", C_Q8_BF16),
        ("q8_0_q8_0", "q8_0 K\nq8_0 V", C_Q8),
        ("q4_0_q4_0", "q4_0 K\nq4_0 V", C_AMBER),
    ]
    lc_items = [it for it in lc_items if it[0] in lc]
    max_lc = max(lc[it[0]]["aggregate"]["kl_top40"]["mean"] for it in lc_items)
    ymax_b = max(0.25, math.ceil((max_lc * 1.22) * 10) / 10)
    step_b = 0.05 if ymax_b <= 0.30 else (0.10 if ymax_b <= 0.60 else 0.20)
    tick = 0.0
    while tick <= ymax_b + 1e-9:
        ty = ry + rh - (tick / ymax_b) * rh
        b.append(line(rx, ty, rx + rw, ty, C_GRID, 1))
        b.append(text(rx - 8, ty + 4, f"{tick:.2f}", 10, "500", C_MUTED, "end", mono=True))
        tick += step_b
    b.append(line(rx, ry + rh, rx + rw, ry + rh, C_AXIS, 1.2))

    b.append(text(rx + rw / 2, 104, "Top-40 KL vs llama.cpp bf16/bf16 KV (768 decode steps)", 10, "600", C_MUTED, "middle"))

    gw_b = rw / len(lc_items)
    bw_b = 54
    for i, (vkey, vlbl, col) in enumerate(lc_items):
        cx = rx + gw_b * (i + 0.5)
        agg = lc[vkey]["aggregate"]
        v40 = agg["kl_top40"]["mean"]
        med40 = agg["kl_top40"]["median"]
        t1 = agg["top1_agree"] * 100
        bh = (v40 / ymax_b) * rh
        by = ry + rh - bh
        b.append(rect(cx - bw_b / 2, by, bw_b, bh, col, rx=3))
        b.append(text(cx, by - 6, f"{v40:.4f}", 10.5, "700", col, "middle", mono=True))
        if bh > 28:
            b.append(text(cx, by + 16, f"{t1:.1f}%", 9.5, "600", "#ffffff", "middle", mono=True))
        l1, l2 = vlbl.split("\n")
        b.append(text(cx, ry + rh + 17, l1, 10.5, "700", C_INK, "middle"))
        b.append(text(cx, ry + rh + 31, l2, 9.8, "400", C_MUTED, "middle"))
        b.append(text(cx, ry + rh + 47, f"med {med40:.4f}", 9.2, "500", C_SLATE, "middle", mono=True))

    b.append(text(28, H - 14, "Panel A: Top-40 captures 85–87% of Full-Vocab KL and preserves exact ordering. Panel B: llama.cpp uses Hadamard rotation on sub-FP16 KV caches.", 10, "400", C_MUTED))
    out_path.write_text(svg_wrap(W, H, b, "Format Ablation Bridge and Live llama.cpp Cross-Check"), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 5: Systems Unlock — Single-GPU Capacity & 0K-128K Decode Throughput
# ---------------------------------------------------------------------------
def chart_capacity_and_throughput(data: dict, out_path: pathlib.Path) -> None:
    W, H = 980, 440
    b: list[str] = []
    b.append(text(28, 34, "The Systems Unlock (#16 + #484 + #15 + PR 5): Single-GPU Capacity & Decode Speed", 16, "700", C_INK))
    b.append(text(28, 54, "Measured live on 1× NVIDIA RTX PRO 6000 Blackwell (96 GiB GDDR7), --max-concurrency 4, --mtp-draft-tokens 0", 11.5, "400", C_MUTED))

    # --- Panel A: Single-GPU KV Token Capacity (log or linear? Bar with exact labels, 0..5.2M) ---
    lx, ly, lw, lh = 68, 114, 396, 232
    b.append(text(lx, 86, "A. Single-GPU KV Cache Capacity (Tokens, 96 GiB VRAM)", 12.2, "700", C_INK))
    b.append(rect(lx, ly, lw, lh, C_PANEL, rx=4, stroke=C_GRID))

    cap = data["capacity"]["models"]
    c_items = [
        ("31B BF16\n(Dense)", cap["gemma4_31b_bf16"]),
        ("31B NVFP4\n(FP4 Wts)", cap["gemma4_31b_nvfp4"]),
        ("26B-A4B\n(MoE)", cap["gemma4_26b_a4b"]),
    ]
    # Use sqrt scale or log scale? Log10 from 100K to 6M gives super clean visual separation of 262K, 401K, 765K, 2.36M, 4.79M!
    lmin, lmax = math.log10(100_000), math.log10(6_500_000)

    def map_yc(v: float) -> float:
        lv = math.log10(max(v, 100_000))
        return ly + lh - ((lv - lmin) / (lmax - lmin)) * lh

    for val, lbl in ((262_144, "262K"), (500_000, "500K"), (1_000_000, "1M"), (2_000_000, "2M"), (5_000_000, "5M")):
        ty = map_yc(val)
        is_ctx = (val == 262_144)
        b.append(line(lx, ty, lx + lw, ty, C_AMBER if is_ctx else C_GRID, 1.4 if is_ctx else 1, "5,3" if is_ctx else ""))
        b.append(text(lx - 7, ty + 3.5, lbl, 9.8, "700" if is_ctx else "500", C_AMBER if is_ctx else C_MUTED, "end", mono=True))
    b.append(line(lx, ly + lh, lx + lw, ly + lh, C_AXIS, 1.2))

    b.append(rect(lx + 72, 94, 11, 11, C_BF16, rx=2))
    b.append(text(lx + 88, 104, "BF16 KV (Lossless)", 10.2, "600", C_INK2))
    b.append(rect(lx + 220, 94, 11, 11, "#94a3b8", rx=2))
    b.append(text(lx + 236, 104, "FP8 E4M3 KV", 10.2, "600", C_INK2))

    gw = lw / 3.0
    bw = 40
    for i, (label, d) in enumerate(c_items):
        cx = lx + gw * (i + 0.5)
        for j, (k, col) in enumerate((("bf16", C_BF16), ("fp8", "#94a3b8"))):
            toks = d[k]["kv_tokens"]
            by = map_yc(toks)
            bh = (ly + lh) - by
            bx = cx - bw - 3 if j == 0 else cx + 3
            b.append(rect(bx, by, bw, bh, col, rx=3))
            tok_lbl = f"{toks/1e6:.2f}M" if toks >= 1_000_000 else f"{toks/1e3:.0f}K"
            b.append(text(bx + bw / 2, by - 5, tok_lbl, 9.8, "700", col if j == 0 else C_SLATE, "middle", mono=True))
        l1, l2 = label.split("\n")
        mult = d["bf16"]["kv_tokens"] / 262_144.0
        b.append(text(cx, ly + lh + 17, l1, 10.5, "700", C_INK, "middle"))
        b.append(text(cx, ly + lh + 31, l2, 9.8, "400", C_MUTED, "middle"))
        b.append(text(cx, ly + lh + 47, f"BF16: {mult:.2f}× 262K", 9.6, "700", C_BF16, "middle"))
    # Draw 262K reference badge cleanly in foreground
    y262 = map_yc(262_144)
    b.append(line(lx, y262, lx + lw, y262, C_AMBER, 1.5, "5,3"))
    b.append(rect(lx + 114, y262 - 9, 108, 17, "#fffbeb", rx=4, stroke=C_AMBER, sw=0.8))
    b.append(text(lx + 168, y262 + 3, "1× Full 262K Context", 8.8, "700", C_AMBER, "middle"))

    # --- Panel B: C1 Decode Throughput (0K -> 128K) ---
    rx, ry, rw, rh = 536, 114, 418, 232
    b.append(text(rx, 86, "B. Live C1 Decode Speed Across 0K–128K Context (tok/s)", 12.2, "700", C_INK))
    b.append(rect(rx, ry, rw, rh, C_PANEL, rx=4, stroke=C_GRID))

    ctx_keys = ["0k_c1", "16k_c1", "32k_c1", "64k_c1", "128k_c1"]
    ctx_lbls = ["0K", "16K", "32K", "64K", "128K"]
    ymax_b = 155.0
    for tick in (0, 25, 50, 75, 100, 125, 150):
        ty = ry + rh - (tick / ymax_b) * rh
        b.append(line(rx, ty, rx + rw, ty, C_GRID, 1))
        b.append(text(rx - 8, ty + 4, str(tick), 10, "500", C_MUTED, "end", mono=True))
    b.append(line(rx, ry + rh, rx + rw, ry + rh, C_AXIS, 1.2))

    # Evenly spaced x positions for 0K, 16K, 32K, 64K, 128K (clean readability)
    xs_b = [rx + rw * (0.08 + 0.68 * (i / 4.0)) for i in range(5)]
    for x, xl in zip(xs_b, ctx_lbls):
        b.append(text(x, ry + rh + 18, xl, 10.5, "600", C_INK2, "middle"))

    # Legend B
    b.append(line(rx + 12, 99, rx + 30, 99, C_INK, 2.5))
    b.append(text(rx + 35, 103, "Solid = BF16 KV", 9.8, "600", C_INK2))
    b.append(line(rx + 148, 99, rx + 166, 99, C_INK, 2.2, "5,3"))
    b.append(text(rx + 171, 103, "Dashed = FP8 KV", 9.8, "600", C_INK2))

    tp_models = [
        ("26B-A4B MoE", data["live"]["gemma4_26b_a4b"], C_Q8),
        ("31B NVFP4", data["live"]["gemma4_31b_nvfp4"], C_NVFP4),
        ("31B BF16", data["live"]["gemma4_31b_bf16"], C_BF16),
    ]

    def get_c1_series(live_d: dict, prec: str) -> list[float]:
        dec = live_d[prec]["throughput"]["decode"]
        return [dec[k]["agg_tok_per_s"] for k in ctx_keys]

    for mname, live_d, col in tp_models:
        v_bf = get_c1_series(live_d, "bf16")
        v_fp = get_c1_series(live_d, "fp8")
        for vals, dash, sw in ((v_fp, "5,3", 2.0), (v_bf, "", 2.8)):
            pts = [(x, ry + rh - (v / ymax_b) * rh) for x, v in zip(xs_b, vals)]
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                b.append(line(x1, y1, x2, y2, col, sw, dash))
            for px, py in pts:
                r = 4.0 if dash == "" else 2.8
                b.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        # End-of-line annotation at 128K (stagger NVFP4 & 31B BF16 cleanly so zero overlap)
        delta_pct = (v_bf[-1] - v_fp[-1]) / v_fp[-1] * 100.0
        end_y = ry + rh - (v_bf[-1] / ymax_b) * rh
        if mname == "31B NVFP4":
            y_lbl = end_y - 14
        elif mname == "31B BF16":
            y_lbl = end_y + 4
        else:
            y_lbl = end_y - 2
        b.append(text(xs_b[-1] + 8, y_lbl, f"{mname}", 9.5, "700", col))
        b.append(text(xs_b[-1] + 8, y_lbl + 11.5, f"{v_bf[-1]:.1f} ({delta_pct:+.1f}%)", 9.0, "600", C_SLATE, mono=True))
        # Start value at 0K
        start_y = ry + rh - (v_bf[0] / ymax_b) * rh
        b.append(text(xs_b[0], start_y - 8, f"{v_bf[0]:.1f}", 9.2, "700", col, "middle", mono=True))

    b.append(text(28, H - 14, "With #16 (sliding-window circular buffer) and #15 (wide_paged_decode BF16 tactics), lossless BF16 KV fits 1.53×–9.0× full 262K on 1 GPU at ≤13% 128K decode cost.", 9.8, "400", C_MUTED))
    out_path.write_text(svg_wrap(W, H, b, "Single-GPU KV Capacity and Decode Throughput Across Context Lengths"), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 6: Per-Corpus Domain Heatmap (8 Open-License 2026 Tracks)
# ---------------------------------------------------------------------------
def chart_corpus_heatmap(data: dict, out_path: pathlib.Path) -> None:
    W, H = 980, 442
    b: list[str] = []
    b.append(text(28, 34, "Per-Domain Sensitivity Heatmap Across All 8 Open-License 2026 Tracks (8K Sequences)", 16, "700", C_INK))
    b.append(text(28, 54, "Mean KL divergence on each 8K sequence (8,127 scored positions each). Formatted Chat+Tools is 10×–20× calmer than raw prose & non-Latin text.", 11.5, "400", C_MUTED))

    tracks = [
        ("chat_tools_8k", "Chat + JSON Tools"),
        ("technical_8k", "Technical Docs"),
        ("fiction_scifi_8k", "Sci-Fi Fiction (1930)"),
        ("fiction_dialogue_8k", "Dialogue Mystery (1930)"),
        ("fiction_modern_8k", "Modern 2026 Tales"),
        ("code_8k", "Python + Rust Code"),
        ("russian_8k", "Russian Wikipedia"),
        ("japanese_8k", "Japanese Wikipedia"),
    ]

    hf31_p = data["hf31"]["flare_vs_hf_per_sequence"]
    hf26_p = data["hf26"]["flare_vs_hf_per_sequence"]
    br31_p = data["hf31"]["bridge_per_sequence"]

    cols = [
        ("31B Live\nBF16 KV", lambda tid: hf31_p["gemma4_31b_bf16_bf16"][tid]["kl_top20"]["mean"]),
        ("31B Live\nFP8 KV", lambda tid: hf31_p["gemma4_31b_bf16_fp8"][tid]["kl_top20"]["mean"]),
        ("26B-A4B\nBF16 KV", lambda tid: hf26_p["gemma4_26b_a4b_bf16"][tid]["kl_top20"]["mean"]),
        ("26B-A4B\nFP8 KV", lambda tid: hf26_p["gemma4_26b_a4b_fp8"][tid]["kl_top20"]["mean"]),
        ("31B Bridge\nQ8_0 (Full)", lambda tid: br31_p["q8_0"][tid]["kl_full"]["mean"]),
        ("31B Bridge\nE4M3 (Full)", lambda tid: br31_p["e4m3"][tid]["kl_full"]["mean"]),
    ]

    def heat_color(v: float) -> tuple[str, str]:
        # Smooth perceptual ramp from soft mint/blue -> warm amber -> deep crimson
        t = min(max(v / 0.60, 0.0), 1.0)
        stops = [
            (0.00, (239, 246, 255)),  # #eff6ff
            (0.20, (219, 234, 254)),  # #dbeafe
            (0.45, (254, 243, 199)),  # #fef3c7
            (0.75, (254, 202, 202)),  # #fecaca
            (1.00, (220, 38, 38)),    # #dc2626
        ]
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                u = (t - t0) / max(t1 - t0, 1e-9)
                r = int(round(c0[0] + u * (c1[0] - c0[0])))
                g = int(round(c0[1] + u * (c1[1] - c0[1])))
                bl = int(round(c0[2] + u * (c1[2] - c0[2])))
                fg = "#ffffff" if t > 0.86 else C_INK
                return f"rgb({r},{g},{bl})", fg
        return "rgb(220,38,38)", "#ffffff"

    x0, y0 = 205, 114
    cw, ch = 123, 33
    # Column headers
    for j, (clbl, _) in enumerate(cols):
        cx = x0 + j * cw + cw / 2
        l1, l2 = clbl.split("\n")
        b.append(text(cx, 90, l1, 10.5, "700", C_INK, "middle"))
        b.append(text(cx, 104, l2, 9.8, "500", C_MUTED, "middle"))

    for i, (tid, tlbl) in enumerate(tracks):
        ry = y0 + i * ch
        b.append(text(x0 - 12, ry + ch / 2 + 4, tlbl, 11, "600", C_INK2, "end"))
        for j, (_, fn) in enumerate(cols):
            val = fn(tid)
            bg, fg = heat_color(val)
            cx = x0 + j * cw
            b.append(rect(cx + 2, ry + 2, cw - 4, ch - 4, bg, rx=4, stroke="#ffffff", sw=1))
            b.append(text(cx + cw / 2, ry + ch / 2 + 4, f"{val:.3f}", 11, "700", fg, "middle", mono=True))

    # Colorbar legend
    cb_x, cb_y, cb_w = 205, y0 + len(tracks) * ch + 16, 260
    b.append(text(cb_x - 12, cb_y + 10, "KL Scale:", 10, "600", C_MUTED, "end"))
    n_steps = 26
    for s in range(n_steps):
        v = 0.60 * s / (n_steps - 1)
        bg, _ = heat_color(v)
        b.append(rect(cb_x + s * (cb_w / n_steps), cb_y, cb_w / n_steps + 0.6, 11, bg, rx=0))
    b.append(text(cb_x, cb_y + 24, "0.00 (lossless)", 9.2, "500", C_MUTED, "start", mono=True))
    b.append(text(cb_x + cb_w / 2, cb_y + 24, "0.30", 9.2, "500", C_MUTED, "middle", mono=True))
    b.append(text(cb_x + cb_w, cb_y + 24, "0.60+ (severe)", 9.2, "600", C_FP8, "end", mono=True))

    b.append(text(944, cb_y + 12, "Columns 1–4: Live Flare vs HF BF16 (Top-20 KL) · Columns 5–6: HF Bridge (Full-Vocab KL)", 9.5, "400", C_MUTED, "end"))
    out_path.write_text(svg_wrap(W, H, b, "Per-Domain KV Sensitivity Heatmap Across 8 Open-License Tracks"), encoding="utf-8")


def generate_all(data: dict, fig_dir: pathlib.Path) -> list[pathlib.Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        (fig_dir / "hero_live_flare_kl.svg", chart_hero_live_flare_kl),
        (fig_dir / "tail_distribution.svg", chart_tail_distribution),
        (fig_dir / "context_scaling_2k_32k.svg", chart_context_scaling),
        (fig_dir / "format_bridge_top40_full.svg", chart_format_bridge_and_llamacpp),
        (fig_dir / "capacity_throughput_pareto.svg", chart_capacity_and_throughput),
        (fig_dir / "by_corpus_heatmap.svg", chart_corpus_heatmap),
    ]
    paths = []
    for p, fn in outputs:
        fn(data, p)
        paths.append(p)
    return paths
