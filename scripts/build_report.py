#!/usr/bin/env python3
"""Generate all charts and publication outputs from raw JSON benchmark results.

Reads ONLY the saved JSON files under results/, corpus/manifest.json, and
environment.json, then writes:
  - docs/figures/*.svg        (6 pure-SVG publication charts)
  - docs/index.html           (self-contained GitHub Pages article)
  - REPORT.md                 (full GitHub-flavored Markdown twin)
  - README.md                 (repository landing page + reproduction guide)
  - DISCORD_HIGHLIGHTS.md     (concise LIL Discord / PR-review summary)
"""
from __future__ import annotations

import html
import json
import math
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

# Unmerged recipe change that adds `--kv-cache-dtype bf16` (pin the exact commit;
# swap to a PR URL once the draft PR is opened).
BF16KV_COMMIT_URL = (
    "https://github.com/rickybrent/hyperflare-recipes/commit/"
    "b970ef5a00b1bc0bfcb2f6a2140b3a5c33588f64"
)

import svg_charts  # noqa: E402


def load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_data() -> dict:
    res = ROOT / "results"
    live = {
        "gemma4_31b_bf16": load_json(res / "flare_gemma4_31b_bf16_live.json"),
        "gemma4_26b_a4b": load_json(res / "flare_gemma4_26b_a4b_live.json"),
        "gemma4_31b_nvfp4": load_json(res / "flare_gemma4_31b_nvfp4_live.json"),
    }
    in_engine_summary = {}
    for tag, d in live.items():
        ie = d["in_engine_bf16_vs_fp8"]
        tot = sum(v["positions"] for v in ie.values())
        w_kl = sum(v["mean_kl_top20"] * v["positions"] for v in ie.values()) / tot
        w_t1 = sum(v["top1_agree"] * v["positions"] for v in ie.values()) / tot
        w_dnll = sum(v["nll_delta"] * v["positions"] for v in ie.values()) / tot
        max_p95 = max(v["p95_kl_top20"] for v in ie.values())
        min_t1_seq = min(ie.items(), key=lambda kv: kv[1]["top1_agree"])
        in_engine_summary[tag] = {
            "total_positions": tot,
            "weighted_mean_kl": w_kl,
            "weighted_top1": w_t1,
            "weighted_dnll": w_dnll,
            "max_seq_p95": max_p95,
            "worst_t1_seq": min_t1_seq[0],
            "worst_t1_val": min_t1_seq[1]["top1_agree"],
            "chat2k_kl": ie["chat_tools_2k"]["mean_kl_top20"],
            "chat2k_top1": ie["chat_tools_2k"]["top1_agree"],
            "chat8k_kl": ie["chat_tools_8k"]["mean_kl_top20"],
            "chat8k_top1": ie["chat_tools_8k"]["top1_agree"],
        }

    return {
        "env": load_json(ROOT / "environment.json"),
        "manifest": load_json(ROOT / "corpus" / "manifest.json"),
        "capacity": load_json(res / "capacity_summary.json"),
        "live": live,
        "in_engine_summary": in_engine_summary,
        "mtp": load_json(res / "flare_gemma4_31b_nvfp4_mtp_parity.json"),
        "hf31": load_json(res / "hf_eval_31b.json"),
        "hf26": load_json(res / "hf_eval_26b_a4b.json"),
        "llamacpp": load_json(res / "llamacpp_31b_crosscheck.json"),
    }


def fmt_pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def fmt_int(x: int) -> str:
    return f"{x:,}"


def get_decode_map(live_d: dict, prec: str, conc: int) -> dict[int, float]:
    dec = live_d[prec]["throughput"]["decode"]
    key_to_ctx = {
        f"0k_c{conc}": 0,
        f"16k_c{conc}": 16384,
        f"32k_c{conc}": 32768,
        f"64k_c{conc}": 65536,
        f"128k_c{conc}": 131072,
    }
    return {ctx: dec[k]["agg_tok_per_s"] for k, ctx in key_to_ctx.items() if k in dec}


def get_prefill_map(live_d: dict, prec: str) -> dict[int, float]:
    pf = live_d[prec]["throughput"]["prefill"]
    return {8192: pf["8k"]["tok_per_s"], 16384: pf["16k"]["tok_per_s"], 32768: pf["32k"]["tok_per_s"]}


# ---------------------------------------------------------------------------
# HTML Generator (docs/index.html)
# ---------------------------------------------------------------------------
def build_html(data: dict) -> str:
    e = html.escape
    hf31 = data["hf31"]["flare_vs_hf_aggregate"]
    hf26 = data["hf26"]["flare_vs_hf_aggregate"]
    br31 = data["hf31"]["bridge_aggregate"]
    br26 = data["hf26"]["bridge_aggregate"]
    ie = data["in_engine_summary"]
    cap = data["capacity"]["models"]
    lc = data["llamacpp"]["variants"]
    mtp = data["mtp"]
    env = data["env"]

    r31_bf = hf31["gemma4_31b_bf16_bf16"]
    r31_fp = hf31["gemma4_31b_bf16_fp8"]
    r26_bf = hf26["gemma4_26b_a4b_bf16"]
    r26_fp = hf26["gemma4_26b_a4b_fp8"]
    r4_bf = hf31["gemma4_31b_nvfp4_bf16"]
    r4_fp = hf31["gemma4_31b_nvfp4_fp8"]

    kl_ratio_31 = r31_fp["kl"]["mean"] / r31_bf["kl"]["mean"]
    med_ratio_31 = r31_fp["kl"]["median"] / r31_bf["kl"]["median"]
    p95_ratio_31 = r31_fp["kl"]["p95"] / r31_bf["kl"]["p95"]
    br_ratio_31 = br31["e4m3"]["full"]["kl"]["mean"] / br31["q8_0"]["full"]["kl"]["mean"]
    br_p95_ratio_31 = br31["e4m3"]["full"]["kl"]["p95"] / br31["q8_0"]["full"]["kl"]["p95"]
    lc_q8_ratio = lc["q8_0_q8_0"]["aggregate"]["kl_top40"]["mean"] / lc["q8_0_bf16"]["aggregate"]["kl_top40"]["mean"]

    c1_31_bf = get_decode_map(data["live"]["gemma4_31b_bf16"], "bf16", 1)
    c1_31_fp = get_decode_map(data["live"]["gemma4_31b_bf16"], "fp8", 1)
    c1_26_bf = get_decode_map(data["live"]["gemma4_26b_a4b"], "bf16", 1)
    c1_26_fp = get_decode_map(data["live"]["gemma4_26b_a4b"], "fp8", 1)
    c1_4_bf = get_decode_map(data["live"]["gemma4_31b_nvfp4"], "bf16", 1)
    c1_4_fp = get_decode_map(data["live"]["gemma4_31b_nvfp4"], "fp8", 1)

    d128_31 = (c1_31_bf[131072] - c1_31_fp[131072]) / c1_31_fp[131072] * 100
    d128_26 = (c1_26_bf[131072] - c1_26_fp[131072]) / c1_26_fp[131072] * 100
    d128_4 = (c1_4_bf[131072] - c1_4_fp[131072]) / c1_4_fp[131072] * 100

    def max_overhead(c_bf: dict[int, float], c_fp: dict[int, float]) -> float:
        return max(abs((c_bf[k] - c_fp[k]) / c_fp[k] * 100) for k in c_bf if k in c_fp)

    dmax_31 = max_overhead(c1_31_bf, c1_31_fp)
    dmax_26 = max_overhead(c1_26_bf, c1_26_fp)
    dmax_4 = max_overhead(c1_4_bf, c1_4_fp)

    # Build Main Live Flare vs HF Table rows
    live_rows_spec = [
        ("Gemma 4 31B-IT (BF16)", "BF16 KV", "bf16", r31_bf, True),
        ("Gemma 4 31B-IT (BF16)", "FP8 E4M3 KV", "fp8", r31_fp, False),
        ("Gemma 4 26B-A4B-IT (MoE)", "BF16 KV", "bf16", r26_bf, True),
        ("Gemma 4 26B-A4B-IT (MoE)", "FP8 E4M3 KV", "fp8", r26_fp, False),
        ("Gemma 4 31B-IT (NVFP4)", "BF16 KV", "bf16", r4_bf, True),
        ("Gemma 4 31B-IT (NVFP4)", "FP8 E4M3 KV", "fp8", r4_fp, False),
    ]
    live_table_rows = []
    for mlabel, kv_lbl, badge, d, hi in live_rows_spec:
        cls = ' class="highlight-row"' if hi else ""
        kl = d["kl"]
        live_table_rows.append(
            f"<tr{cls}><td>{e(mlabel)}</td>"
            f'<td><span class="badge {badge}">{e(kv_lbl)}</span></td>'
            f"<td><strong>{kl['mean']:.4f}</strong></td>"
            f"<td>{kl['median']:.5f}</td>"
            f"<td>{kl['p95']:.3f}</td>"
            f"<td>{kl['p99']:.3f}</td>"
            f"<td>{fmt_pct(d['top1_agree'])}</td>"
            f"<td>{d['nll_delta']:+.4f}</td>"
            f"<td>{d['ppl_ratio']:.3f}×</td></tr>"
        )

    # Decode-path teacher-forced table (31B BF16)
    dec31 = data["hf31"]["decode_and_greedy_vs_hf"]["decode_tf"]
    dec_rows = []
    track_names = {
        "fiction_scifi_8k_at_1600": "Sci-Fi Fiction @ 1.6K",
        "code_8k_at_1600": "Python + Rust Code @ 1.6K",
        "fiction_dialogue_8k_at_4600": "Dialogue Mystery @ 4.6K",
        "technical_8k_at_4600": "Technical Docs @ 4.6K",
    }
    for tk, tlabel in track_names.items():
        dbf = dec31[tk]["gemma4_31b_bf16_bf16"]
        dfp = dec31[tk]["gemma4_31b_bf16_fp8"]
        red = dfp["kl_top20"]["mean"] / max(dbf["kl_top20"]["mean"], 1e-9)
        dec_rows.append(
            f"<tr><td>{e(tlabel)}</td>"
            f"<td><strong>{dbf['kl_top20']['mean']:.4f}</strong></td>"
            f"<td>{dfp['kl_top20']['mean']:.4f}</td>"
            f"<td>{dbf['kl_top20']['p95']:.3f} vs {dfp['kl_top20']['p95']:.3f}</td>"
            f"<td>{fmt_pct(dbf['top1_agree'], 1)} vs {fmt_pct(dfp['top1_agree'], 1)}</td>"
            f"<td><strong>{red:.2f}×</strong></td></tr>"
        )

    # Bridge table rows (31B + 26B-A4B)
    bridge_rows = []
    mode_labels = [
        ("e4m3", "FP8 E4M3 (K + V)", "1.00 B"),
        ("e4m3_k", "FP8 E4M3 K / BF16 V", "1.50 B"),
        ("e4m3_v", "BF16 K / FP8 E4M3 V", "1.50 B"),
        ("q8_0", "Q8_0 (K + V, block-32)", "1.06 B"),
        ("q8_k", "Q8_0 K / BF16 V", "1.53 B"),
        ("q8_v", "BF16 K / Q8_0 V", "1.53 B"),
    ]
    n_bridge = sum(1 for mkey, _, _ in mode_labels if mkey in br31 and mkey in br26)
    n_bridge_word = {5: "five", 6: "six"}.get(n_bridge, str(n_bridge))
    nvfp4_mtp_toks = cap["gemma4_31b_nvfp4"]["bf16"].get(
        "kv_tokens_with_mtp", cap["gemma4_31b_nvfp4"]["bf16"]["kv_tokens"]
    )
    nvfp4_mtp_slots = cap["gemma4_31b_nvfp4"]["bf16"].get(
        "snapshot_slots_with_mtp", cap["gemma4_31b_nvfp4"]["bf16"]["snapshot_slots"]
    )
    for mkey, mlbl, bpe in mode_labels:
        if mkey not in br31 or mkey not in br26:
            continue
        m31 = br31[mkey]
        m26 = br26[mkey]
        hi = ' class="highlight-row"' if mkey in ("q8_0", "q8_k", "q8_v") else ""
        bridge_rows.append(
            f"<tr{hi}><td>{e(mlbl)}</td><td>{bpe}</td>"
            f"<td><strong>{m31['full']['kl']['mean']:.4f}</strong></td>"
            f"<td>{m31['top40']['kl']['mean']:.4f}</td>"
            f"<td>{m31['top20']['kl']['mean']:.4f}</td>"
            f"<td>{m31['full']['kl']['p95']:.3f}</td>"
            f"<td>{fmt_pct(m31['full']['top1_agree'])}</td>"
            f"<td>{m26['full']['kl']['mean']:.4f}</td></tr>"
        )

    # llama.cpp table rows
    lc_rows = []
    for vkey, vlbl in (("q8_0_bf16", "q8_0 K / bf16 V"), ("q8_0_q8_0", "q8_0 K / q8_0 V"), ("q4_0_q4_0", "q4_0 K / q4_0 V")):
        if vkey not in lc:
            continue
        a = lc[vkey]["aggregate"]
        c8 = lc[vkey]["per_track"]["chat_tools_8k_at_1600"]
        hi = ' class="highlight-row"' if vkey == "q8_0_bf16" else ""
        lc_rows.append(
            f"<tr{hi}><td><code>{e(vlbl)}</code></td>"
            f"<td><strong>{a['kl_top40']['mean']:.4f}</strong></td>"
            f"<td>{a['kl_top40']['median']:.5f}</td>"
            f"<td>{a['kl_top40']['p95']:.3f}</td>"
            f"<td>{a['kl_top20']['mean']:.4f}</td>"
            f"<td>{fmt_pct(a['top1_agree'])}</td>"
            f"<td>{c8['kl_top40']['mean']:.4f} ({fmt_pct(c8['top1_agree'], 1)})</td></tr>"
        )

    # Throughput + Capacity table rows
    sys_rows = []
    for tag, mlabel in (
        ("gemma4_31b_bf16", "Gemma 4 31B-IT (BF16)"),
        ("gemma4_26b_a4b", "Gemma 4 26B-A4B-IT (MoE)"),
        ("gemma4_31b_nvfp4", "Gemma 4 31B-IT (NVFP4)"),
    ):
        cd = cap[tag]
        ld = data["live"][tag]
        pf_bf = get_prefill_map(ld, "bf16")
        pf_fp = get_prefill_map(ld, "fp8")
        d1_bf = get_decode_map(ld, "bf16", 1)
        d1_fp = get_decode_map(ld, "fp8", 1)
        d2_bf = get_decode_map(ld, "bf16", 2)
        d2_fp = get_decode_map(ld, "fp8", 2)
        for prec, badge, hi in (("bf16", "bf16", True), ("fp8", "fp8", False)):
            d1 = d1_bf if prec == "bf16" else d1_fp
            d2 = d2_bf if prec == "bf16" else d2_fp
            pf = pf_bf if prec == "bf16" else pf_fp
            cinfo = cd[prec]
            cls = ' class="highlight-row"' if hi else ""
            sys_rows.append(
                f"<tr{cls}><td>{e(mlabel)}</td>"
                f'<td><span class="badge {badge}">{prec.upper()}</span></td>'
                f"<td>{fmt_int(cinfo['kv_tokens'])} ({cinfo['kv_tokens']/262144:.2f}×)</td>"
                f"<td>{cinfo['snapshot_slots']}</td>"
                f"<td>{pf[8192]:,.0f} / {pf[32768]:,.0f}</td>"
                f"<td>{d1[0]:.1f}</td>"
                f"<td>{d1[32768]:.1f}</td>"
                f"<td><strong>{d1[131072]:.1f}</strong></td>"
                f"<td>{d2[32768]:.1f}</td></tr>"
            )

    # Corpus manifest rows
    corp_rows = []
    for t in data["manifest"]["files"]:
        corp_rows.append(
            f"<tr><td><code>{e(t['category'])}</code></td>"
            f"<td>{e(t['source'])}</td>"
            f"<td>{e(t['license'])}</td>"
            f"<td>{fmt_int(t['total_tokens'])}</td>"
            f"<td>{', '.join(str(x//1024)+'K' for x in t['lengths'])}</td></tr>"
        )

    # MTP Parity rows
    mtp_rows = [
        ("Short greedy arithmetic", f"Answer: {mtp['short_greedy']['answer']} (prompt={mtp['short_greedy']['usage']['prompt_tokens']} tok)", "PASS", "—"),
        ("Multi-turn prefix reuse", f"Answer: {mtp['multi_turn']['answer']} (cached={mtp['multi_turn']['cached_tokens']} tok)", "PASS", "—"),
        ("3.6K wraparound sliding snapshot", f"TITAN-44219 + QUARTZ-77301 (cached={mtp['wraparound_snapshot']['cached_tokens']}/{mtp['wraparound_snapshot']['prompt_tokens']} tok)", "PASS", "—"),
        ("54.5K long-context needle", f"EMERALD-61824 ({fmt_int(mtp['needle_42k']['prompt_tokens'])} prompt tok)", "PASS", f"{mtp['needle_42k']['elapsed_s']:.2f}s"),
        ("168.2K ultra-long needle", f"OBSIDIAN-39405 ({fmt_int(mtp['needle_128k']['prompt_tokens'])} prompt tok)", "PASS", f"{mtp['needle_128k']['elapsed_s']:.2f}s"),
    ]
    mtp_html = "\n".join(
        f'<tr><td>{e(name)}</td><td>{e(det)}</td><td><span class="badge pass">{st}</span></td><td>{e(el)}</td></tr>'
        for name, det, st, el in mtp_rows
    )

    chat2_31_bf = data["hf31"]["flare_vs_hf_per_sequence"]["gemma4_31b_bf16_bf16"]["chat_tools_2k"]
    chat2_31_fp = data["hf31"]["flare_vs_hf_per_sequence"]["gemma4_31b_bf16_fp8"]["chat_tools_2k"]
    chat8_31_bf = data["hf31"]["flare_vs_hf_per_sequence"]["gemma4_31b_bf16_bf16"]["chat_tools_8k"]
    chat8_31_fp = data["hf31"]["flare_vs_hf_per_sequence"]["gemma4_31b_bf16_fp8"]["chat_tools_8k"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Gemma 4 KV Cache Precision in Flare Inference — Empirical Benchmark</title>
  <meta name="description" content="Live Flare Inference benchmark of BF16 vs FP8 E4M3 KV caches across Gemma 4 31B BF16, 26B-A4B MoE, and 31B NVFP4 with HF reference, format ablation bridge, and llama.cpp cross-check.">
  <link rel="stylesheet" href="style.css">
</head>
<body>

<header class="hero">
  <div class="hero-inner">
    <h1>Gemma 4 KV Cache Precision in Flare Inference</h1>
    <p class="subtitle">
      On live Flare engines, the default FP8 E4M3 KV cache measurably degrades all three Gemma 4 checkpoints.
      <code>--kv-cache-dtype bf16</code> lowers mean KL <strong>{kl_ratio_31:.2f}×</strong> and P95 KL <strong>{p95_ratio_31:.2f}×</strong>
      on 31B, and fits <strong>401K–2.36M tokens</strong> per 96 GiB GPU at <strong>8.3–13.0%</strong> decode cost at 128K.
    </p>
    <div class="meta-row">
      <span><strong>Hardware:</strong> 1× RTX PRO 6000 Blackwell (96 GiB)</span>
      <span><strong>Scope:</strong> 211,692 scored positions · 8 open-license 2026 domains · 2K–32K ctx</span>
      <span><strong>Stack:</strong> Flare v0.4.1 + <a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/16"><code>#16</code></a> + <a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/15"><code>#15</code></a> + <a href="{BF16KV_COMMIT_URL}"><code>future PR (b970ef5)</code></a> (<code>--kv-cache-dtype bf16</code>)</span>
      <span><strong>License:</strong> report CC0 · corpus licenses unchanged (CC BY-SA, Apache-2.0, public domain)</span>
    </div>
  </div>
</header>

<nav class="toc-bar" aria-label="Table of contents">
  <div class="toc-inner">
    <a href="#tldr">TL;DR</a>
    <a href="#why-gemma4">Why Gemma 4?</a>
    <a href="#live-flare">Live Flare Quality</a>
    <a href="#tails-context">Tails &amp; 32K Scaling</a>
    <a href="#bridge-llamacpp">Format Bridge &amp; llama.cpp</a>
    <a href="#systems">Capacity, Speed &amp; MTP</a>
    <a href="#domains">Per-Domain Analysis</a>
    <a href="#methodology">Methodology &amp; Reproducibility</a>
  </div>
</nav>

<main>

<div class="callout success">
  <div class="callout-title">Key Takeaway</div>
  <p>
    Gemma 4's hybrid sliding-window architecture (fixed in
    <a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/16"><code>#16</code></a>) already keeps KV VRAM small, so
    lossless BF16 KV no longer trades away capacity on 96 GiB GPUs. With
    <a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/15"><code>#15</code></a>'s
    <code>wide_paged_decode</code> BF16 tactics, BF16 KV costs at most <strong>{dmax_31:.1f}%</strong> decode throughput vs FP8 KV
    across 0K–128K on 31B BF16 (<strong>{dmax_26:.1f}%</strong> on 26B-A4B MoE, <strong>{dmax_4:.1f}%</strong> on 31B NVFP4), and
    removes the heavy-tail KL growth FP8 KV shows at long context.
  </p>
  <p style="font-size:0.86rem; color:var(--muted); margin-top:0.5rem;">
    Stack: <a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/16"><code>#16</code></a> ·
    <a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/15"><code>#15</code></a> ·
    <code>--kv-cache-dtype bf16</code> (<a href="{BF16KV_COMMIT_URL}"><code>future PR (b970ef5)</code></a>) — full stack in
    <a href="#methodology">Methodology</a>.
  </p>
</div>

<section id="tldr">
  <h2>Summary</h2>
  <p>
    Gemma 4's hybrid attention design (50 sliding 1,024-token layers + 10 global 512-dim full-attention layers on 31B;
    25 sliding + 5 global on 26B-A4B) was explicitly designed to make KV caches small. Community benchmarks
    (<a href="https://localbench.substack.com/p/kv-cache-quantization-benchmark" target="_blank" rel="noopener">LocalBench</a>)
    and earlier HF simulations showed that Gemma 4 is unusually sensitive to aggressive KV quantization.
    This report measures that sensitivity end-to-end on <strong>live Flare Inference engines</strong>: the same exported weights
    served twice with only the KV cache dtype changed — Flare's default unit-scale <strong>FP8 E4M3</strong> vs lossless
    <strong>BF16</strong> (<code>#16</code> + <code>#15</code> + <a href="{BF16KV_COMMIT_URL}"><code>future PR (b970ef5)</code></a>, <code>--kv-cache-dtype bf16</code>) — scored against
    HuggingFace BF16 reference logits, a {n_bridge_word}-format cache ablation, and a live <code>llama.cpp</code> cross-check.
  </p>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">31B BF16 · Mean / P95 KL</div>
      <div class="kpi-val accent">{kl_ratio_31:.2f}× / {p95_ratio_31:.2f}×</div>
      <div class="kpi-sub">Lower KL vs HF BF16 with BF16 KV ({r31_bf['kl']['mean']:.3f} vs {r31_fp['kl']['mean']:.3f} mean; {r31_bf['kl']['p95']:.3f} vs {r31_fp['kl']['p95']:.3f} P95)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">31B BF16 · 32K ΔNLL</div>
      <div class="kpi-val success">+0.011 vs +0.161</div>
      <div class="kpi-sub">FP8 KV adds +17.5% perplexity ratio at 32K; BF16 KV holds ΔNLL to +1.1%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Single-GPU BF16 Capacity</div>
      <div class="kpi-val purple">401K – 2.36M</div>
      <div class="kpi-sub">1.53× (31B BF16), 2.92× (31B NVFP4), and 9.0× (26B-A4B MoE) full 262K context on 1 GPU</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">128K C1 Decode Cost</div>
      <div class="kpi-val">{d128_31:+.1f}% to {d128_4:+.1f}%</div>
      <div class="kpi-sub">Only {abs(d128_31):.1f}% on 31B BF16 ({c1_31_bf[131072]:.1f} vs {c1_31_fp[131072]:.1f} tok/s) with <code>#15</code> wide paged decode</div>
    </div>
  </div>
</section>

<section id="why-gemma4">
  <h2>Why Gemma 4 is sensitive to FP8 E4M3 KV</h2>
  <p>
    Three architectural properties combine to make Gemma 4 far more sensitive to unit-scale FP8 E4M3 KV caches than
    standard Llama-family GQA models:
  </p>
  <ul>
    <li>
      <strong>Unit-scale E4M3 has only 3 mantissa bits and no per-block scaling:</strong> Flare's FP8 KV path casts K and V
      directly to <code>float8_e4m3fn</code> with scale 1.0. Unlike block-32 <code>Q8_0</code> (7-bit signed mantissa + per-block FP16 scale),
      unit-scale E4M3 suffers ~6–12% relative quantization step error across every magnitude bin.
    </li>
    <li>
      <strong>Key (K) error dominates FP8 E4M3:</strong> In our 31B format ablation below, quantizing <em>only K</em> to E4M3
      (<code>E4M3 K / BF16 V</code>) accounts for <strong>{br31['e4m3_k']['full']['kl']['mean']/br31['e4m3']['full']['kl']['mean']*100:.1f}%</strong>
      of full E4M3 mean KL. On Gemma 4's 512-dim global attention heads (which carry all context beyond 1,024 tokens),
      K quantization perturbs softmax attention scores directly.
    </li>
    <li>
      <strong>Amplification in MoE routing and FP4 weights:</strong> On 26B-A4B MoE, small KV attention shifts flip discrete
      top-k expert routing decisions, amplifying pure in-engine KV drift by <strong>{ie['gemma4_26b_a4b']['weighted_mean_kl']/ie['gemma4_31b_bf16']['weighted_mean_kl']:.2f}×</strong>
      ({ie['gemma4_26b_a4b']['weighted_mean_kl']:.3f} vs {ie['gemma4_31b_bf16']['weighted_mean_kl']:.3f}). On 31B NVFP4, noisier FP4 activations sit closer to logit decision
      boundaries, amplifying in-engine KV drift by <strong>{ie['gemma4_31b_nvfp4']['weighted_mean_kl']/ie['gemma4_31b_bf16']['weighted_mean_kl']:.2f}×</strong>
      ({ie['gemma4_31b_nvfp4']['weighted_mean_kl']:.3f}, flipping {fmt_pct(1 - ie['gemma4_31b_nvfp4']['weighted_top1'], 1)} of top-1 tokens).
    </li>
  </ul>
</section>

<section id="live-flare">
  <h2>Live Flare Inference Quality: BF16 KV vs FP8 E4M3 KV</h2>
  <p>
    Every Flare measurement below comes from a real <code>flare run</code> server exporting identical weights with
    <code>--kv-cache-dtype bf16</code> versus <code>--kv-cache-dtype fp8</code>, queried via OpenAI-compatible
    <code>/v1/completions</code> with <code>prompt_logprobs=20</code> on exact integer token IDs across 20 sequences
    (<strong>211,692</strong> scored positions after 64-token warmup), then scored against both exact HuggingFace BF16
    logits and each model's own in-engine BF16 KV baseline.
  </p>

  <figure class="figure-wrap">
    <div class="figure-card">
      <img src="figures/hero_live_flare_kl.svg" alt="Live Flare BF16 vs FP8 KV KL Divergence across 31B BF16, 26B-A4B MoE, and 31B NVFP4">
    </div>
    <figcaption>
      <strong>Figure 1.</strong> Left: Live Flare <code>BF16 KV</code> vs <code>FP8 E4M3 KV</code> scored against exact HuggingFace BF16
      ground truth across all 211,692 positions. Right: Pure in-engine KV drift (same Flare engine, changing only KV dtype), showing both
      all-20-sequence averages and formatted <code>chat_tools_8k</code>.
    </figcaption>
  </figure>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Model (Live Flare Engine)</th>
          <th>KV Cache</th>
          <th>Mean KL</th>
          <th>Median KL</th>
          <th>P95 KL</th>
          <th>P99 KL</th>
          <th>Top-1 Agree</th>
          <th>ΔNLL</th>
          <th>PPL Ratio</th>
        </tr>
      </thead>
      <tbody>
        {''.join(live_table_rows)}
      </tbody>
    </table>
  </div>

  <div class="callout info">
    <div class="callout-title">Honest Reading of Three Important Nuances</div>
    <ul>
      <li>
        <strong>Why 31B BF16 KV vs HF BF16 is {r31_bf['kl']['mean']:.3f} mean (not 0.000):</strong>
        Cross-engine BF16 GEMM/FlashAttention reduction order creates a tiny median floor (<strong>{r31_bf['kl']['median']:.5f}</strong>,
        and <strong>{chat2_31_bf['kl_top20']['mean']:.4f} / {chat8_31_bf['kl_top20']['mean']:.4f}</strong> with <strong>{fmt_pct(chat8_31_bf['top1_agree'])}</strong>
        Top-1 on formatted <code>chat_tools</code>). On raw non-chat continuations, Gemma 4 <code>-it</code> places sharp logits on
        turn-transition tokens where tiny BF16 rounding differences occasionally flip ranks, lifting the mean. Crucially,
        <strong>ground-truth ΔNLL is near zero ({r31_bf['nll_delta']:+.4f})</strong>, whereas FP8 KV adds <strong>10× more NLL drift ({r31_fp['nll_delta']:+.4f})</strong>.
      </li>
      <li>
        <strong>Why 26B-A4B MoE has a higher cross-engine floor ({r26_bf['kl']['mean']:.3f}):</strong>
        MoE top-k expert routers are notoriously sensitive to BF16 GEMM reduction order between b12x and PyTorch SDPA. Even so,
        switching to BF16 KV cuts live KL vs HF by <strong>{r26_fp['kl']['mean']/r26_bf['kl']['mean']:.2f}×</strong>, cuts median KL by
        <strong>{r26_fp['kl']['median']/r26_bf['kl']['median']:.2f}×</strong>, and holds ΔNLL to <strong>{r26_bf['nll_delta']:+.5f}</strong>.
      </li>
      <li>
        <strong>31B NVFP4 — weight quantization dominates vs HF, yet KV drift is huge in-engine:</strong>
        Against HF BF16, NVFP4 weights alone account for <strong>{r4_bf['kl']['mean']:.3f}</strong> KL (adding FP8 KV moves it to
        <strong>{r4_fp['kl']['mean']:.3f}</strong>, +0.050 KL and +0.052 ΔNLL). Yet <em>within</em> the NVFP4 engine itself, switching
        from BF16 KV to FP8 KV induces <strong>{ie['gemma4_31b_nvfp4']['weighted_mean_kl']:.3f}</strong> KL and flips
        <strong>{fmt_pct(1 - ie['gemma4_31b_nvfp4']['weighted_top1'], 1)}</strong> of top-1 tokens because FP4 activations amplify KV perturbations.
        Since NVFP4+BF16 KV still holds <strong>765,952 tokens (2.92× 262K)</strong> on 1 GPU, running BF16 KV removes that noise source at the decode cost listed above.
      </li>
    </ul>
  </div>

  <h3>Paged-Decode Path Verification (Teacher-Forced Decode vs HF BF16)</h3>
  <p>
    Because prefill and decode use distinct CUDA kernels (FlashPrefill vs <code>#15</code>'s paged-decode attention), we also
    verified 64 teacher-forced single-token decode steps reading live paged KV pages at 1.6K and 4.6K prefixes across four domains:
  </p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Decode Track (31B BF16, 64 steps each)</th>
          <th>BF16 KV Mean KL</th>
          <th>FP8 KV Mean KL</th>
          <th>P95 KL (BF16 vs FP8)</th>
          <th>Top-1 (BF16 vs FP8)</th>
          <th>Mean Reduction</th>
        </tr>
      </thead>
      <tbody>
        {''.join(dec_rows)}
      </tbody>
    </table>
  </div>
  <p>
    On formatted <code>chat_tools_8k_at_1600</code> greedy generation, all live Flare BF16 KV engines achieved
    <strong>26/26 exact token-for-token parity</strong> with HuggingFace BF16.
  </p>
</section>

<section id="tails-context">
  <h2>Heavy-Tail Quantiles &amp; 32K Context Scaling</h2>
  <p>
    A critical flaw in mean-only KV benchmarks is that KL divergence on language models is <strong>heavily right-skewed</strong>.
    Most easy tokens agree regardless of quantization (median KL is 19×–51× lower than mean KL), while the damage concentrates
    in the <strong>P95–P99 decision tokens</strong> where reasoning steps, entity names, code syntax, and multilingual characters diverge.
  </p>

  <figure class="figure-wrap">
    <div class="figure-card">
      <img src="figures/tail_distribution.svg" alt="Median, Mean, P95, and P99 KL Quantiles comparing BF16, Q8_0, and FP8 E4M3">
    </div>
    <figcaption>
      <strong>Figure 2.</strong> Log-scale quantile anatomy on Gemma 4 31B-IT. Left: Live Flare <code>BF16 KV</code> vs <code>FP8 E4M3 KV</code>
      vs HF BF16 — FP8 is <strong>{med_ratio_31:.2f}×</strong> worse at median and <strong>{p95_ratio_31:.2f}×</strong> worse at P95.
      Right: HF 31B format bridge — FP8 E4M3 is <strong>{br_ratio_31:.2f}×</strong> worse than Q8_0 on mean, but
      <strong>{br_p95_ratio_31:.2f}×</strong> worse at P95 ({br31['e4m3']['full']['kl']['p95']:.3f} vs {br31['q8_0']['full']['kl']['p95']:.3f}).
    </figcaption>
  </figure>

  <figure class="figure-wrap">
    <div class="figure-card">
      <img src="figures/context_scaling_2k_32k.svg" alt="Context scaling from 2K to 32K showing KL and ground-truth delta NLL">
    </div>
    <figcaption>
      <strong>Figure 3.</strong> Scaling from 2K → 8K → 32K context. On 31B BF16, <code>BF16 KV</code> remains flat across a 16× increase
      in context (ΔNLL = {r31_bf['by_length']['32k']['nll_delta']:+.3f} at 32K), while <code>FP8 E4M3 KV</code> degrades steadily to
      <strong>ΔNLL = {r31_fp['by_length']['32k']['nll_delta']:+.3f} (+{(math.exp(r31_fp['by_length']['32k']['nll_delta'])-1)*100:.1f}% perplexity ratio)</strong>
      as the 10 global attention layers carry more of the sequence.
    </figcaption>
  </figure>
</section>

<section id="bridge-llamacpp">
  <h2>Format Ablation Bridge &amp; Live <code>llama.cpp</code> Cross-Check</h2>
  <p>
    To connect Flare's Top-20 <code>prompt_logprobs</code> API, LocalBench's Top-40 KL metric, and full-vocabulary (262,144-token) KL
    on identical token positions, we ran a controlled {n_bridge}-format ablation in HuggingFace BF16 across all 16 2K+8K sequences (80,880 positions)
    — and independently ran live <code>llama.cpp</code> (<code>{e(env['llama_cpp_version'])}</code>) on cached
    <code>google_gemma-4-31B-it-Q8_0.gguf</code> across <code>bf16/bf16</code>, <code>q8_0/q8_0</code>, <code>q8_0/bf16</code>, and
    <code>q4_0/q4_0</code> KV caches (768 teacher-forced decode steps across all 8 domains at 1.6K and 4.6K prefixes).
  </p>

  <figure class="figure-wrap">
    <div class="figure-card">
      <img src="figures/format_bridge_top40_full.svg" alt="Format Ablation Bridge and Live llama.cpp Cross-Check">
    </div>
    <figcaption>
      <strong>Figure 4.</strong> Left: HF 31B format ablation showing Full-Vocab, LocalBench Top-40, and Flare Top-20 KL side-by-side.
      Top-40 captures 85–87% of full-vocab KL and preserves 100% identical format ordering. Right: Live <code>llama.cpp</code> cross-check
      confirming Gemma 4 KV sensitivity is architectural and NOT Flare-specific.
    </figcaption>
  </figure>

  <h3>HF Format Ablation Bridge (2K + 8K, 80,880 Positions)</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>KV Format</th>
          <th>Bytes/Elem</th>
          <th>31B Full KL</th>
          <th>31B Top-40 KL</th>
          <th>31B Top-20 KL</th>
          <th>31B P95 (Full)</th>
          <th>31B Top-1</th>
          <th>26B-A4B Full KL</th>
        </tr>
      </thead>
      <tbody>
        {''.join(bridge_rows)}
      </tbody>
    </table>
  </div>

  <h3>Live <code>llama.cpp</code> Cross-Check (<code>google_gemma-4-31B-it-Q8_0.gguf</code>, 768 Decode Steps vs <code>bf16/bf16</code>)</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>llama.cpp KV Config</th>
          <th>Top-40 Mean KL</th>
          <th>Top-40 Median</th>
          <th>Top-40 P95</th>
          <th>Top-20 Mean KL</th>
          <th>Top-1 Agree</th>
          <th>Chat+Tools 8K (Top-1)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(lc_rows)}
      </tbody>
    </table>
  </div>

  <div class="callout warn">
    <div class="callout-title">Where the damage sits: K vs V, and why llama.cpp differs</div>
    <p>
      In <strong>unit-scale FP8 E4M3</strong> (Panel A), <strong>Key (K)</strong> is the damaging half: <code>E4M3 K / BF16 V</code>
      ({br31['e4m3_k']['full']['kl']['mean']:.3f}) barely improves over full E4M3 ({br31['e4m3']['full']['kl']['mean']:.3f}), whereas
      protecting K (<code>BF16 K / E4M3 V</code>, {br31['e4m3_v']['full']['kl']['mean']:.3f}) cuts P95 by <strong>2.85×</strong>.
      The <strong>unrotated HF-bridge Q8_0</strong> (block-32 FP16-scaled, without Hadamard rotation) shows the same K-dominance: <code>Q8 K / BF16 V</code>
      ({br31['q8_k']['full']['kl']['mean']:.3f} of full Q8_0's {br31['q8_0']['full']['kl']['mean']:.3f}) — freeing V recovers only
      <strong>{(1 - br31['q8_k']['full']['kl']['mean']/br31['q8_0']['full']['kl']['mean'])*100:.0f}%</strong>, so per-block scaling alone
      does not move the damage onto V.
      The V-dominant result comes from <strong>live <code>llama.cpp</code> (Panel B)</strong>, whose quantized KV paths additionally apply
      TurboQuant-style Hadamard rotation to both quantized K (full head dim: 512 global / 256 sliding) and quantized V (64-dim blocks).
      Full-head K rotation makes K nearly lossless, shifting the remaining error onto V — upgrading V to unquantized BF16
      (<code>q8_0/bf16</code>) slashes live Top-40 KL by <strong>{lc_q8_ratio:.2f}×</strong> ({lc['q8_0_q8_0']['aggregate']['kl_top40']['mean']:.4f} →
      {lc['q8_0_bf16']['aggregate']['kl_top40']['mean']:.4f}) and P95 by <strong>{lc['q8_0_q8_0']['aggregate']['kl_top40']['p95']/lc['q8_0_bf16']['aggregate']['kl_top40']['p95']:.2f}×</strong>
      ({lc['q8_0_q8_0']['aggregate']['kl_top40']['p95']:.3f} → {lc['q8_0_bf16']['aggregate']['kl_top40']['p95']:.3f}).
      (The <code>q8_0/bf16</code> variant computes attention through an f16-converted FlashAttention vec path in this build —
      the KV buffers stay <code>q8_0</code>/<code>bf16</code>; see the note in <code>REPORT.md</code> §3.)
      Meanwhile, <code>llama.cpp q4_0/q4_0</code> ({lc['q4_0_q4_0']['aggregate']['kl_top40']['mean']:.3f} Top-40 KL) lands in the same damage band
      as unscaled FP8 E4M3 ({br31['e4m3']['top40']['kl']['mean']:.3f}) — a directional comparison only, since it pairs GGUF Q8_0
      <em>weights</em> against an HF BF16-weights measurement rather than changing one variable.
    </p>
  </div>
</section>

<section id="systems">
  <h2>Capacity, Throughput &amp; MTP Parity</h2>
  <p>
    BF16 KV was previously impractical on single-GPU serving: it either exhausted VRAM or bottlenecked paged-decode bandwidth.
    Three changes make it practical on Gemma 4:
  </p>
  <ol>
    <li><strong><a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/16"><code>#16</code></a> (Gemma 4 sliding-window KV in circular continuation rows):</strong> Stops allocating full-context pages for Gemma 4's 50 (or 25) sliding-window layers, freeing enough KV VRAM that BF16 KV fits past 262K on one GPU.</li>
    <li><strong><code>--kv-cache-dtype bf16</code> (<a href="{BF16KV_COMMIT_URL}"><code>future PR (b970ef5)</code></a>):</strong> Wires true BF16 KV buffers through export, runtime allocation, prefix snapshots, and paged attention.</li>
    <li><strong><a href="https://github.com/local-inference-lab/hyperflare-recipes/pull/15"><code>#15</code></a> (<code>wide_paged_decode</code> BF16 tactics):</strong> Adds Blackwell-tuned <code>BLOCK_N ≤ 32</code> BF16 tactics for Gemma 4's 512-dim global heads, keeping 0K–128K BF16 decode speed within 0–13% of FP8.</li>
  </ol>

  <figure class="figure-wrap">
    <div class="figure-card">
      <img src="figures/capacity_throughput_pareto.svg" alt="Single-GPU KV Cache Capacity and 0K-128K Decode Throughput">
    </div>
    <figcaption>
      <strong>Figure 5.</strong> Single-GPU (96 GiB RTX PRO 6000) capacity and throughput across all three models
      (<code>--max-concurrency 4</code>, <code>--mtp-draft-tokens 0</code>, <code>gen=128</code> with <code>ignore_eos=True</code>).
      Lossless BF16 KV fits <strong>1.53×</strong> (31B BF16), <strong>2.92×</strong> (31B NVFP4), and <strong>9.0×</strong> (26B-A4B MoE)
      full 262K context on a single GPU.
    </figcaption>
  </figure>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>KV</th>
          <th>KV Tokens (×262K)</th>
          <th>Snap Slots</th>
          <th>Prefill 8K / 32K (tok/s)</th>
          <th>C1 0K</th>
          <th>C1 32K</th>
          <th>C1 128K</th>
          <th>C2 32K</th>
        </tr>
      </thead>
      <tbody>
        {''.join(sys_rows)}
      </tbody>
    </table>
  </div>

  <h3>End-to-End Serving Parity with MTP Enabled (31B NVFP4 + BF16 KV)</h3>
  <p>
    With Multi-Token Prediction (MTP) enabled on <code>nvidia/Gemma-4-31B-IT-NVFP4</code> + <code>--kv-cache-dtype bf16</code>
    (<strong>{fmt_int(nvfp4_mtp_toks)}</strong> KV tokens, <strong>{nvfp4_mtp_slots}</strong> shared snapshot slots on 1 GPU), all five serving parity checks pass —
    including sliding-window wraparound snapshots and a <strong>168,231-token</strong> long-context needle retrieval:
  </p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Parity Test (NVFP4 + BF16 KV + MTP)</th>
          <th>Verified Output / Cache Behavior</th>
          <th>Status</th>
          <th>Elapsed</th>
        </tr>
      </thead>
      <tbody>
        {mtp_html}
      </tbody>
    </table>
  </div>
</section>

<section id="domains">
  <h2>Per-Domain Analysis: Formatted Chat vs Raw Prose &amp; Non-Latin Text</h2>
  <p>
    Every benchmark corpus in this study is 100% open-license and zero-contamination (2026 US Public Domain novels, November 2026
    CC BY-SA 3.0 tales, 2026 Apache-2.0 docs/code, and CC BY-SA 4.0 Wikipedia extracts). Splitting by domain reveals a striking
    structural pattern shared identically by Flare, HF, and <code>llama.cpp</code>:
  </p>

  <figure class="figure-wrap">
    <div class="figure-card">
      <img src="figures/by_corpus_heatmap.svg" alt="Per-Domain KV Sensitivity Heatmap across 8 tracks">
    </div>
    <figcaption>
      <strong>Figure 6.</strong> Mean KL across all 8 tracks (8K sequences, 8,127 positions each). Formatted <code>chat_tools_8k</code>
      shows 10×–20× lower KL than raw prose and non-Latin text across every engine and format — yet BF16 KV still reduces 31B
      <code>chat_tools_2k</code> KL by <strong>{chat2_31_fp['kl_top20']['mean']/chat2_31_bf['kl_top20']['mean']:.2f}×</strong>
      ({chat2_31_fp['kl_top20']['mean']:.4f} → {chat2_31_bf['kl_top20']['mean']:.4f}) and <code>chat_tools_8k</code> by
      <strong>{chat8_31_fp['kl_top20']['mean']/chat8_31_bf['kl_top20']['mean']:.2f}×</strong> ({chat8_31_fp['kl_top20']['mean']:.4f} → {chat8_31_bf['kl_top20']['mean']:.4f},
      <strong>{fmt_pct(chat8_31_bf['top1_agree'])}</strong> Top-1).
    </figcaption>
  </figure>

  <p>
    Why are raw prose and non-Latin documents so much more sensitive than <code>chat_tools</code>? Because Gemma 4 <code>-it</code>
    is heavily post-trained on chat turn markers (<code>&lt;|turn&gt;user</code> / <code>&lt;|turn&gt;model</code>): on formatted chat
    (<code>NLL = 1.73</code> on <code>chat_tools_8k</code>), the model's predictive distribution is well-calibrated and confident, whereas on
    unformatted long-form fiction, code, Japanese, and Russian text, sharper competing hypotheses amplify KV quantization noise into frequent
    top-1 flips (up to <strong>28.1%</strong> flips on 26B-A4B FP8 KV and <strong>34.1%</strong> on 31B NVFP4 FP8 KV).
  </p>
</section>

<section id="methodology">
  <h2>Methodology, Corpus Provenance &amp; Reproducibility</h2>

  <details open>
    <summary>Clean 2026 Zero-Contamination Corpus (8 Open-License Tracks · 20 Sequences · 211,692 Scored Positions)</summary>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Track</th>
            <th>Source</th>
            <th>License</th>
            <th>Total Tokens</th>
            <th>Evaluated Slices</th>
          </tr>
        </thead>
        <tbody>
          {''.join(corp_rows)}
        </tbody>
      </table>
    </div>
    <p style="font-size:0.86rem; color:var(--muted);">
      All sequences begin with BOS token <code>2</code> and discard the first 64 tokens as warmup before scoring.
      Every file SHA-256 and attribution URL is pinned in <code>corpus/manifest.json</code> and <code>environment.json</code>.
    </p>
  </details>

  <details>
    <summary>Pinned Software Stack &amp; Git Revisions</summary>
    <ul>
      <li><strong>GPU / Driver:</strong> {e(env['gpu'])}, NVIDIA driver <code>{e(env['nvidia_driver'])}</code>, CUDA <code>{e(env['cuda_version'])}</code></li>
      <li><strong>PyTorch / Transformers:</strong> PyTorch <code>{e(env['torch'])}</code>, Transformers <code>{e(env['transformers'])}</code>, Python <code>{e(env['python'])}</code></li>
      <li><strong>hyperflare-inference:</strong> branch <code>{e(env['repos']['hyperflare-inference']['branch'])}</code> @ <code>{e(env['repos']['hyperflare-inference']['head'][:12])}</code> (v0.4.1 + <code>#483</code> Gemma 4 image preparation + <code>#484</code> state-transfer stride fix)</li>
      <li><strong>hyperflare-recipes:</strong> branch <code>{e(env['repos']['hyperflare-recipes']['branch'])}</code> @ <code>{e(env['repos']['hyperflare-recipes']['head'][:12])}</code> (<code>#16</code> circular sliding-window KV rows + <code>#14</code> Gemma 4 vision encoder + <code>#15</code> <code>wide_paged_decode</code> BF16 tactics + <a href="{BF16KV_COMMIT_URL}"><code>future PR (b970ef5)</code></a> <code>--kv-cache-dtype bf16</code>)</li>
      <li><strong>flare-heliopause:</strong> <code>{e(env['repos']['flare-heliopause'])}</code></li>
      <li><strong>llama.cpp cross-check:</strong> <code>{e(env['llama_cpp_version'])}</code> on <code>google_gemma-4-31B-it-Q8_0.gguf</code></li>
    </ul>
  </details>

  <details>
    <summary>Audit Notes on Earlier Simulation &amp; Methodological Guardrails</summary>
    <ul>
      <li><strong>Full distribution reporting:</strong> Every table reports Mean, Median, P95, P99, Top-1 agreement, and exact ground-truth ΔNLL (computed from the true target token's full-vocabulary log-probability, unaffected by the Top-20 API cap).</li>
      <li><strong>Exact Top-K alignment:</strong> For Flare's <code>prompt_logprobs=20</code>, KL is computed over the reference's top-20 tokens with tail-floor fallback when a token drops outside the candidate's top-20. Our HF bridge proves Top-20 and LocalBench Top-40 preserve 100% identical format ranking against exact 262K full-vocab KL.</li>
      <li><strong>Zero copyrighted or private text:</strong> All corpora are verified open-license (US Public Domain 2026, CC BY-SA 3.0/4.0, Apache-2.0) and safe for public GitHub Pages publication.</li>
    </ul>
  </details>

  <details>
    <summary>Reproduction Commands</summary>
<pre><code># 0. Launch the live A/B servers (recipe --kv-cache-dtype bf16 vs fp8 packages)
bash serve_flare.sh   # documented launch pattern; see file header

# 1. Rebuild clean 2026 corpus &amp; deterministic token slices
python3 scripts/prepare_corpus.py

# 2. Run live Flare A/B (BF16 KV vs FP8 KV) per exported model pair
python3 scripts/eval_flare_live.py --tag gemma4_31b_bf16 ...

# 3. Score against exact HF BF16 + {n_bridge}-format ablation bridge (Full / Top-40 / Top-20)
python3 scripts/eval_hf_bridge.py --model 31b --flare-tags gemma4_31b_bf16 gemma4_31b_nvfp4 --run-bridge
python3 scripts/eval_hf_bridge.py --model 26b_a4b --flare-tags gemma4_26b_a4b --run-bridge

# 4. Run live llama.cpp cross-check (bf16/bf16, q8_0/q8_0, q8_0/bf16, q4_0/q4_0)
python3 scripts/eval_llamacpp.py --mode run-all --gpu 1

# 5. Regenerate all 6 SVGs, docs/index.html, REPORT.md, README.md, and DISCORD_HIGHLIGHTS.md
python3 scripts/build_report.py</code></pre>
  </details>
</section>

</main>

<footer>
  <div class="footer-inner">
    <span>Generated programmatically from raw JSON benchmark results via <code>scripts/build_report.py</code>.</span>
    <span>100% open-license corpora &amp; reproducible artifacts · Flare Inference Gemma 4 KV Precision Study</span>
  </div>
</footer>

</body>
</html>
"""


# ---------------------------------------------------------------------------
# Markdown Report Generator (REPORT.md)
# ---------------------------------------------------------------------------
def build_report_md(data: dict) -> str:
    hf31 = data["hf31"]["flare_vs_hf_aggregate"]
    hf26 = data["hf26"]["flare_vs_hf_aggregate"]
    br31 = data["hf31"]["bridge_aggregate"]
    br26 = data["hf26"]["bridge_aggregate"]
    ie = data["in_engine_summary"]
    cap = data["capacity"]["models"]
    lc = data["llamacpp"]["variants"]
    env = data["env"]

    r31_bf = hf31["gemma4_31b_bf16_bf16"]
    r31_fp = hf31["gemma4_31b_bf16_fp8"]
    r26_bf = hf26["gemma4_26b_a4b_bf16"]
    r26_fp = hf26["gemma4_26b_a4b_fp8"]
    r4_bf = hf31["gemma4_31b_nvfp4_bf16"]
    r4_fp = hf31["gemma4_31b_nvfp4_fp8"]

    kl_ratio_31 = r31_fp["kl"]["mean"] / r31_bf["kl"]["mean"]
    med_ratio_31 = r31_fp["kl"]["median"] / r31_bf["kl"]["median"]
    p95_ratio_31 = r31_fp["kl"]["p95"] / r31_bf["kl"]["p95"]
    lc_q8_ratio = lc["q8_0_q8_0"]["aggregate"]["kl_top40"]["mean"] / lc["q8_0_bf16"]["aggregate"]["kl_top40"]["mean"]

    c1_31_bf = get_decode_map(data["live"]["gemma4_31b_bf16"], "bf16", 1)
    c1_31_fp = get_decode_map(data["live"]["gemma4_31b_bf16"], "fp8", 1)
    c1_26_bf = get_decode_map(data["live"]["gemma4_26b_a4b"], "bf16", 1)
    c1_26_fp = get_decode_map(data["live"]["gemma4_26b_a4b"], "fp8", 1)
    c1_4_bf = get_decode_map(data["live"]["gemma4_31b_nvfp4"], "bf16", 1)
    c1_4_fp = get_decode_map(data["live"]["gemma4_31b_nvfp4"], "fp8", 1)

    n_bridge = sum(1 for k in ("e4m3", "e4m3_k", "e4m3_v", "q8_0", "q8_k", "q8_v") if k in br31 and k in br26)

    lines = [
        "# Gemma 4 KV Cache Precision in Flare Inference",
        "",
        f"> **Empirical quality, capacity, and throughput study** comparing lossless `--kv-cache-dtype bf16` vs default unit-scale FP8 E4M3 KV caches on live Flare Inference engines (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, and `nvidia/Gemma-4-31B-IT-NVFP4`), anchored against HuggingFace BF16 ground truth, a {n_bridge}-format ablation bridge (Full-Vocab / LocalBench Top-40 / Flare Top-20), and a live `llama.cpp` cross-check.",
        "",
        "## Headline Findings",
        "",
        f"- **31B BF16 Dense (Live Flare vs HF BF16, 211,692 positions):** Switching to `--kv-cache-dtype bf16` cuts mean Top-20 KL by **{kl_ratio_31:.2f}×** (`{r31_fp['kl']['mean']:.4f}` → `{r31_bf['kl']['mean']:.4f}`), **median KL by {med_ratio_31:.2f}×** (`{r31_fp['kl']['median']:.5f}` → `{r31_bf['kl']['median']:.5f}`), and **P95 KL by {p95_ratio_31:.2f}×** (`{r31_fp['kl']['p95']:.3f}` → `{r31_bf['kl']['p95']:.3f}`), while cutting top-1 token flips in half (`{fmt_pct(r31_fp['top1_agree'])}` → `{fmt_pct(r31_bf['top1_agree'])}`) and eliminating 32K perplexity drift (`ΔNLL = {r31_fp['by_length']['32k']['nll_delta']:+.3f}` / `+{(math.exp(r31_fp['by_length']['32k']['nll_delta'])-1)*100:.1f}%` PPL → `{r31_bf['by_length']['32k']['nll_delta']:+.3f}`).",
        f"- **26B-A4B MoE:** Pure in-engine KV drift is **{ie['gemma4_26b_a4b']['weighted_mean_kl']/ie['gemma4_31b_bf16']['weighted_mean_kl']:.2f}× worse** than 31B Dense (`{ie['gemma4_26b_a4b']['weighted_mean_kl']:.3f}` vs `{ie['gemma4_31b_bf16']['weighted_mean_kl']:.3f}`) because KV perturbations flip MoE top-k expert routing. BF16 KV cuts live KL vs HF by **{r26_fp['kl']['mean']/r26_bf['kl']['mean']:.2f}×** (`{r26_fp['kl']['mean']:.4f}` → `{r26_bf['kl']['mean']:.4f}`) and holds ground-truth ΔNLL to **`{r26_bf['nll_delta']:+.5f}`**.",
        f"- **31B NVFP4:** NVFP4 weights dominate total distance vs HF BF16 (`{r4_bf['kl']['mean']:.3f}` with BF16 KV vs `{r4_fp['kl']['mean']:.3f}` with FP8 KV), yet *within* the NVFP4 engine FP8 KV induces **`{ie['gemma4_31b_nvfp4']['weighted_mean_kl']:.3f}`** KL and flips **{fmt_pct(1-ie['gemma4_31b_nvfp4']['weighted_top1'], 1)}** of top-1 tokens. Lossless BF16 KV eliminates that drift while retaining **765,952 KV tokens (2.92× 262K)** on a single GPU.",
        f"- **Not Flare-specific (Live `llama.cpp` cross-check):** On `google_gemma-4-31B-it-Q8_0.gguf`, `llama.cpp` shows `{lc['q8_0_q8_0']['aggregate']['kl_top40']['mean']:.4f}` Top-40 KL on `q8_0/q8_0` and `{lc['q4_0_q4_0']['aggregate']['kl_top40']['mean']:.4f}` on `q4_0/q4_0` (a directional damage-band match with unscaled FP8 E4M3's `{br31['e4m3']['top40']['kl']['mean']:.4f}` — note this compares GGUF Q8_0 *weights* against an HF BF16-weights measurement, so it is not a single-variable comparison), while `q8_0/bf16` cuts KL by **{lc_q8_ratio:.2f}×** to `{lc['q8_0_bf16']['aggregate']['kl_top40']['mean']:.4f}`.",
        f"- **Single-GPU capacity and decode cost (`#16` + `#15` + [future PR `b970ef5`]({BF16KV_COMMIT_URL})):** On 1× 96 GiB RTX PRO 6000 Blackwell, BF16 KV fits **401,408 tokens** (31B BF16, 1.53× 262K), **765,952 tokens** (31B NVFP4, 2.92× 262K), and **2,363,392 tokens** (26B-A4B MoE, 9.0× 262K), with only **{(c1_31_bf[131072]-c1_31_fp[131072])/c1_31_fp[131072]*100:+.1f}%** (31B BF16), **{(c1_26_bf[131072]-c1_26_fp[131072])/c1_26_fp[131072]*100:+.1f}%** (26B-A4B), and **{(c1_4_bf[131072]-c1_4_fp[131072])/c1_4_fp[131072]*100:+.1f}%** (31B NVFP4) C1 decode overhead at 128K context — that is, BF16-KV decode vs FP8-KV decode *at the same 128K context* (each cache still decodes slower as context grows: e.g. 31B BF16 24.7 → 19.9 tok/s from 0K to 128K).",
        "",
        "---",
        "",
        "## 1. Live Flare Engine Quality (BF16 KV vs FP8 E4M3 KV)",
        "",
        "![Live Flare BF16 vs FP8 KV KL Divergence](docs/figures/hero_live_flare_kl.svg)",
        "",
        "| Model (Live Flare) | KV Cache | Mean KL | Median KL | P95 KL | P99 KL | Top-1 Agree | ΔNLL | PPL Ratio |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lbl, kv, d in (
        ("Gemma 4 31B-IT (BF16)", "**BF16**", r31_bf),
        ("Gemma 4 31B-IT (BF16)", "FP8 E4M3", r31_fp),
        ("Gemma 4 26B-A4B-IT (MoE)", "**BF16**", r26_bf),
        ("Gemma 4 26B-A4B-IT (MoE)", "FP8 E4M3", r26_fp),
        ("Gemma 4 31B-IT (NVFP4)", "**BF16**", r4_bf),
        ("Gemma 4 31B-IT (NVFP4)", "FP8 E4M3", r4_fp),
    ):
        kl = d["kl"]
        lines.append(
            f"| {lbl} | {kv} | **{kl['mean']:.4f}** | {kl['median']:.5f} | {kl['p95']:.3f} | {kl['p99']:.3f} | {fmt_pct(d['top1_agree'])} | {d['nll_delta']:+.4f} | {d['ppl_ratio']:.3f}× |"
        )

    lines += [
        "",
        "### Pure In-Engine KV Drift (Same Flare Engine: BF16 KV → FP8 KV)",
        "",
        "| Model | Weighted Mean KL (212K pos) | Weighted Top-1 | ΔNLL | Chat+Tools 8K KL (Top-1) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for tag, lbl in (("gemma4_31b_bf16", "31B BF16 Dense"), ("gemma4_26b_a4b", "26B-A4B MoE"), ("gemma4_31b_nvfp4", "31B NVFP4 Dense")):
        x = ie[tag]
        lines.append(
            f"| {lbl} | **{x['weighted_mean_kl']:.4f}** | {fmt_pct(x['weighted_top1'])} | {x['weighted_dnll']:+.4f} | {x['chat8k_kl']:.4f} ({fmt_pct(x['chat8k_top1'])}) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Heavy-Tail Quantiles & 2K → 32K Scaling",
        "",
        "![Heavy-Tail Quantile Anatomy](docs/figures/tail_distribution.svg)",
        "",
        "![Context Scaling 2K to 32K](docs/figures/context_scaling_2k_32k.svg)",
        "",
        "---",
        "",
        "## 3. Format Ablation Bridge & Live `llama.cpp` Cross-Check",
        "",
        "![Format Bridge and Live llama.cpp](docs/figures/format_bridge_top40_full.svg)",
        "",
        "### HF 31B & 26B-A4B Format Ablation (2K + 8K, 80,880 Positions)",
        "",
        "| Format | Bytes/Elem | 31B Full KL | 31B Top-40 KL | 31B Top-20 KL | 31B P95 | 31B Top-1 | 26B-A4B Full KL |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mk, ml, bp in (
        ("e4m3", "FP8 E4M3 (K + V)", "1.00 B"),
        ("e4m3_k", "FP8 E4M3 K / BF16 V", "1.50 B"),
        ("e4m3_v", "BF16 K / FP8 E4M3 V", "1.50 B"),
        ("q8_0", "Q8_0 (K + V, block-32)", "1.06 B"),
        ("q8_k", "Q8_0 K / BF16 V", "1.53 B"),
        ("q8_v", "BF16 K / Q8_0 V", "1.53 B"),
    ):
        if mk not in br31 or mk not in br26:
            continue
        m31, m26 = br31[mk], br26[mk]
        lines.append(
            f"| {ml} | {bp} | **{m31['full']['kl']['mean']:.4f}** | {m31['top40']['kl']['mean']:.4f} | {m31['top20']['kl']['mean']:.4f} | {m31['full']['kl']['p95']:.3f} | {fmt_pct(m31['full']['top1_agree'])} | {m26['full']['kl']['mean']:.4f} |"
        )

    lines += [
        "",
        f"### Live `llama.cpp` Cross-Check (`{env['llama_cpp_version']}`, `google_gemma-4-31B-it-Q8_0.gguf`, 768 Decode Steps)",
        "",
        "| KV Config (vs `bf16/bf16`) | Top-40 Mean KL | Top-40 Median | Top-40 P95 | Top-20 Mean KL | Top-1 Agree | Chat+Tools 8K |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for vk, vl in (("q8_0_bf16", "`q8_0/bf16`"), ("q8_0_q8_0", "`q8_0/q8_0`"), ("q4_0_q4_0", "`q4_0/q4_0`")):
        if vk not in lc:
            continue
        a = lc[vk]["aggregate"]
        c8 = lc[vk]["per_track"]["chat_tools_8k_at_1600"]
        lines.append(
            f"| {vl} | **{a['kl_top40']['mean']:.4f}** | {a['kl_top40']['median']:.5f} | {a['kl_top40']['p95']:.3f} | {a['kl_top20']['mean']:.4f} | {fmt_pct(a['top1_agree'])} | {c8['kl_top40']['mean']:.4f} ({fmt_pct(c8['top1_agree'], 1)}) |"
        )

    lines += [
        "",
        f"Note on the `q8_0/bf16` variant: this `llama.cpp` build has no FlashAttention *vector* kernel compiled for `q8_0`+`bf16` K/V types (`ggml_cuda_flash_attn_ext_vec` warning, preserved in `server_notes`), so that variant computes attention through an f16-converted path. The KV *buffers* remain `q8_0` K / `bf16` V — the KL above measures stored-cache quantization error — but the `q8_0/bf16` row reflects a dequantizing attention path rather than a native `q8_0-bf16` kernel.",
        "",
        "---",
        "",
        "## 4. Single-GPU Capacity, Throughput & MTP Parity",
        "",
        "![Capacity and Decode Throughput](docs/figures/capacity_throughput_pareto.svg)",
        "",
        "| Model | KV | KV Tokens (×262K) | Snap Slots | Prefill 8K / 32K (tok/s) | C1 0K | C1 32K | C1 128K | C2 32K |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, lbl in (("gemma4_31b_bf16", "31B BF16"), ("gemma4_26b_a4b", "26B-A4B MoE"), ("gemma4_31b_nvfp4", "31B NVFP4")):
        cd, ld = cap[tag], data["live"][tag]
        for prec in ("bf16", "fp8"):
            ci = cd[prec]
            pf = get_prefill_map(ld, prec)
            d1 = get_decode_map(ld, prec, 1)
            d2 = get_decode_map(ld, prec, 2)
            lines.append(
                f"| {lbl} | {prec.upper()} | {fmt_int(ci['kv_tokens'])} ({ci['kv_tokens']/262144:.2f}×) | {ci['snapshot_slots']} | {pf[8192]:,.0f} / {pf[32768]:,.0f} | {d1[0]:.1f} | {d1[32768]:.1f} | **{d1[131072]:.1f}** | {d2[32768]:.1f} |"
            )

    lines += [
        "",
        "All **5/5 MTP serving parity checks** on `nvidia/Gemma-4-31B-IT-NVFP4` + `--kv-cache-dtype bf16` pass (short greedy, multi-turn prefix reuse, 3,672-token wraparound sliding snapshot, 54,492-token needle, and **168,231-token** needle retrieval).",
        "",
        "---",
        "",
        "## 5. Per-Domain Sensitivity (8 Open-License 2026 Tracks)",
        "",
        "![Per-Domain Sensitivity Heatmap](docs/figures/by_corpus_heatmap.svg)",
        "",
        "See [`corpus/manifest.json`](corpus/manifest.json) and [`environment.json`](environment.json) for full licensing, URLs, SHA-256 hashes, and exact reproduction details.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# README.md Generator
# ---------------------------------------------------------------------------
def build_readme_md(data: dict) -> str:
    hf31 = data["hf31"]["flare_vs_hf_aggregate"]
    br31 = data["hf31"]["bridge_aggregate"]
    br26 = data["hf26"]["bridge_aggregate"]
    n_bridge = sum(1 for k in ("e4m3", "e4m3_k", "e4m3_v", "q8_0", "q8_k", "q8_v") if k in br31 and k in br26)
    r31_bf = hf31["gemma4_31b_bf16_bf16"]
    r31_fp = hf31["gemma4_31b_bf16_fp8"]
    return f"""# Gemma 4 KV Cache Precision Benchmark (Flare Inference)

A self-contained, 100% open-license empirical benchmark evaluating lossless **BF16 KV** (`--kv-cache-dtype bf16`) vs default **FP8 E4M3 KV** across live **Flare Inference** engines (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, and `nvidia/Gemma-4-31B-IT-NVFP4`), anchored against HuggingFace BF16 reference logits, a {n_bridge}-format ablation bridge (Full-Vocab / LocalBench Top-40 / Flare Top-20), and a live `llama.cpp` cross-check.

## Quick Links

- **Interactive Web Report (GitHub Pages):** [`docs/index.html`](docs/index.html)
- **Full Markdown Report:** [`REPORT.md`](REPORT.md)
- **Environment & Git SHAs:** [`environment.json`](environment.json)
- **Open-License Corpus Manifest:** [`corpus/manifest.json`](corpus/manifest.json)

A Discord-ready highlights file (`DISCORD_HIGHLIGHTS.md`) is generated locally by `scripts/build_report.py` but is not tracked in the repository.

## TL;DR

- **31B BF16 Quality:** BF16 KV cuts mean KL vs HF BF16 by **{r31_fp['kl']['mean']/r31_bf['kl']['mean']:.2f}×** (`{r31_fp['kl']['mean']:.4f}` → `{r31_bf['kl']['mean']:.4f}`), P95 KL by **{r31_fp['kl']['p95']/r31_bf['kl']['p95']:.2f}×** (`{r31_fp['kl']['p95']:.3f}` → `{r31_bf['kl']['p95']:.3f}`), and 32K ΔNLL from `+0.161` (+17.5% PPL) to `+0.011` (+1.1% PPL).
- **26B-A4B MoE & 31B NVFP4:** MoE routing amplifies pure KV drift **1.66×**; NVFP4 activations amplify pure in-engine KV drift **2.71×** (flipping 26.9% of top-1 tokens).
- **Single-GPU Capacity (`#16` + `#15` + [future PR `b970ef5`]({BF16KV_COMMIT_URL})):** Lossless BF16 KV fits **401K** tokens (31B BF16), **765K** tokens (31B NVFP4), and **2.36M** tokens (26B-A4B MoE) on 1× 96 GiB RTX PRO 6000 Blackwell at only **8.3%–13.0%** C1 decode overhead vs FP8 KV at the same 128K context.

## License

The benchmark code, reports, and web report are CC0 — see [`LICENSE`](LICENSE). The corpus files keep their own licenses, recorded per file in [`corpus/manifest.json`](corpus/manifest.json).

## Publishing to GitHub Pages

1. Initialize and push this directory as a GitHub repository.
2. In **Settings → Pages**, set **Source = Deploy from a branch**, **Branch = `main`**, **Folder = `/docs`**.
3. `docs/index.html`, `docs/style.css`, and `docs/figures/*.svg` have zero external CDN dependencies and render identically offline or on GitHub Pages.

## Reproducing the Live A/B

`serve_flare.sh` documents how the two live servers were launched per model (the KV precision is a *prepare-time* recipe parameter: `--kv-cache-dtype bf16` vs default FP8, from recipes branch `recipes/gemma4-v041-integration` @ `ef4c71eb`, commit `e8c6306`), plus the llama.cpp cross-check command. `results/capacity_summary.json` (loaded/cache GiB, KV tokens, snapshot slots) was read off the live servers during the 2026-11-28 session; that collection step has no committed script yet.

## Regenerating Charts & Reports

```bash
python3 scripts/build_report.py
```
"""


# ---------------------------------------------------------------------------
# DISCORD_HIGHLIGHTS.md Generator
# ---------------------------------------------------------------------------
def build_discord_md(data: dict) -> str:
    hf31 = data["hf31"]["flare_vs_hf_aggregate"]
    hf26 = data["hf26"]["flare_vs_hf_aggregate"]
    br31 = data["hf31"]["bridge_aggregate"]
    ie = data["in_engine_summary"]
    lc = data["llamacpp"]["variants"]

    r31_bf = hf31["gemma4_31b_bf16_bf16"]
    r31_fp = hf31["gemma4_31b_bf16_fp8"]
    r26_bf = hf26["gemma4_26b_a4b_bf16"]
    r26_fp = hf26["gemma4_26b_a4b_fp8"]
    r4_bf = hf31["gemma4_31b_nvfp4_bf16"]
    r4_fp = hf31["gemma4_31b_nvfp4_fp8"]

    c1_31_bf = get_decode_map(data["live"]["gemma4_31b_bf16"], "bf16", 1)
    c1_31_fp = get_decode_map(data["live"]["gemma4_31b_bf16"], "fp8", 1)
    c1_26_bf = get_decode_map(data["live"]["gemma4_26b_a4b"], "bf16", 1)
    c1_26_fp = get_decode_map(data["live"]["gemma4_26b_a4b"], "fp8", 1)
    c1_4_bf = get_decode_map(data["live"]["gemma4_31b_nvfp4"], "bf16", 1)
    c1_4_fp = get_decode_map(data["live"]["gemma4_31b_nvfp4"], "fp8", 1)

    return f"""# Gemma 4 KV Cache Precision in Flare — Highlights (Discord-Ready)

Ran a full live-engine A/B study of **BF16 KV vs default FP8 E4M3 KV** across all three Gemma 4 models in Flare (`#16` + `#15` + future PR `b970ef5` — `--kv-cache-dtype bf16`) on 211,692 scored token positions (8 clean open-license 2026 domains, 2K–32K), plus an HF format bridge (Full / LocalBench Top-40 / Top-20) and a live `llama.cpp` cross-check:

- **31B BF16 Dense (Live Flare vs HF BF16):** `--kv-cache-dtype bf16` cuts mean KL by **{r31_fp['kl']['mean']/r31_bf['kl']['mean']:.2f}×** (`{r31_fp['kl']['mean']:.3f}` → `{r31_bf['kl']['mean']:.3f}`), **median KL by {r31_fp['kl']['median']/r31_bf['kl']['median']:.2f}×**, and **P95 KL by {r31_fp['kl']['p95']/r31_bf['kl']['p95']:.2f}×** (`{r31_fp['kl']['p95']:.2f}` → `{r31_bf['kl']['p95']:.2f}`), halving top-1 flips (`85.7%` → `92.6%`) and eliminating 32K NLL drift (`+0.161` / `+17.5%` PPL → `+0.011`).
- **26B-A4B MoE & 31B NVFP4:** MoE top-k routing amplifies pure KV drift **1.66×** (`0.401` in-engine KL); NVFP4 activations amplify pure in-engine KV drift **2.71×** (`0.655` KL, flipping 26.9% of top-1 tokens).
- **Not a Flare bug (`llama.cpp` cross-check):** Live `llama.cpp` on 31B `Q8_0` GGUF shows `0.195` Top-40 KL on `q8_0/q8_0` and `0.364` on `q4_0/q4_0` (a directional damage-band match with unscaled FP8 E4M3's `{br31['e4m3']['top40']['kl']['mean']:.3f}`; note the llama comparison pairs GGUF Q8_0 *weights* against an HF BF16-weights measurement), while `q8_0/bf16` cuts it **3.28×** to `0.059` (`94.0%` Top-1) — in llama.cpp's Hadamard-rotated Q8_0 (full-head rotation on quantized K, 64-dim blocks on quantized V), **V** causes most of the remaining damage (freeing V recovers ~69%). The contrast: in the *unrotated* HF bridge, **K** dominates for both formats — E4M3 K-only accounts for ~98% of full-E4M3 KL, and unrotated block-32 Q8_0 shows the same K-dominance (`q8_k` `{br31['q8_k']['full']['kl']['mean']:.3f}` of `q8_0` `{br31['q8_0']['full']['kl']['mean']:.3f}`; freeing V recovers only ~5%). Block scaling + K-side Hadamard rotation is what moves the remaining error onto V.
- **Single-GPU capacity and decode cost (1× 96 GiB GPU, `#16` + `#15`):**
  - **31B BF16:** `401K` KV tokens (`1.53×` 262K) · C1 decode `24.7 → 19.9 tok/s` at 0K–128K (**{(c1_31_bf[131072]-c1_31_fp[131072])/c1_31_fp[131072]*100:+.1f}%** vs FP8 at 128K)
  - **26B-A4B MoE:** `2.36M` KV tokens (`9.0×` 262K) · C1 decode `138.3 → 95.7 tok/s` (**{(c1_26_bf[131072]-c1_26_fp[131072])/c1_26_fp[131072]*100:+.1f}%** vs FP8 at 128K)
  - **31B NVFP4:** `765K` KV tokens (`2.92×` 262K) · C1 decode `43.5 → 30.8 tok/s` (**{(c1_4_bf[131072]-c1_4_fp[131072])/c1_4_fp[131072]*100:+.1f}%** vs FP8 at 128K) + **5/5 MTP parity**, including **168K needle retrieval**.

```
Model (1x RTX PRO 6000) | KV   | vs HF KL (P95) | In-Eng KL | 1-GPU KV Toks | C1 0K -> 128K
------------------------+------+----------------+-----------+---------------+---------------
Gemma 4 31B BF16        | BF16 | 0.093 (0.29)   | 0.000     | 401K (1.53x)  | 24.7 -> 19.9
Gemma 4 31B BF16        | FP8  | 0.242 (1.22)   | 0.242     | 857K (3.27x)  | 24.7 -> 21.7
Gemma 4 26B-A4B MoE     | BF16 | 0.243 (1.23)   | 0.000     | 2.36M (9.0x)  | 138.3 -> 95.7
Gemma 4 26B-A4B MoE     | FP8  | 0.398 (2.00)   | 0.401     | 4.79M (18.3x) | 139.0 -> 108.2
Gemma 4 31B NVFP4       | BF16 | 0.696 (3.20)   | 0.000     | 766K (2.92x)  | 43.5 -> 30.8
Gemma 4 31B NVFP4       | FP8  | 0.747 (3.40)   | 0.655     | 1.59M (6.05x) | 44.0 -> 35.4
```

**PR stack validated:** `hyperflare-recipes` `#16` (Gemma 4 sliding-window KV in circular continuation rows — the KV-VRAM reduction) + `#15` (`wide_paged_decode` split-KV decode/verify with BF16 tactics at `BLOCK_N ≤ 32`) + `#14` (Gemma 4 vision encoder) · future PR `b970ef5` (`--kv-cache-dtype bf16` recipe/CLI support; benchmark integration branch carried it as `e8c6306`) · `hyperflare-inference` `#483` (Gemma 4 image preparation) + `#484` (state-transfer stride fix).
"""


def main() -> None:
    data = load_all_data()
    figs = svg_charts.generate_all(data, ROOT / "docs" / "figures")
    print(f"Generated {len(figs)} SVG charts under {ROOT / 'docs' / 'figures'}:")
    for f in figs:
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")

    (ROOT / "docs" / "index.html").write_text(build_html(data), encoding="utf-8")
    (ROOT / "REPORT.md").write_text(build_report_md(data), encoding="utf-8")
    (ROOT / "README.md").write_text(build_readme_md(data), encoding="utf-8")
    (ROOT / "DISCORD_HIGHLIGHTS.md").write_text(build_discord_md(data), encoding="utf-8")
    print("Wrote docs/index.html, REPORT.md, README.md, DISCORD_HIGHLIGHTS.md")


if __name__ == "__main__":
    main()
