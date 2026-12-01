# Gemma 4 KV Cache Precision in Flare Inference

> **Empirical quality, capacity, and throughput study** comparing lossless `--kv-cache-dtype bf16` vs default unit-scale FP8 E4M3 KV caches on live Flare Inference engines (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, and `nvidia/Gemma-4-31B-IT-NVFP4`), anchored against HuggingFace BF16 ground truth, a 6-format ablation bridge (Full-Vocab / LocalBench Top-40 / Flare Top-20), and a live `llama.cpp` cross-check.

## Headline Findings

- **31B BF16 Dense (Live Flare vs HF BF16, 211,692 positions):** Switching to `--kv-cache-dtype bf16` cuts mean Top-20 KL by **2.61×** (`0.2417` → `0.0926`), **median KL by 5.64×** (`0.01214` → `0.00215`), and **P95 KL by 4.16×** (`1.220` → `0.293`), while cutting top-1 token flips in half (`85.73%` → `92.63%`) and eliminating 32K perplexity drift (`ΔNLL = +0.161` / `+17.5%` PPL → `+0.011`).
- **26B-A4B MoE:** Pure in-engine KV drift is **1.66× worse** than 31B Dense (`0.401` vs `0.242`) because KV perturbations flip MoE top-k expert routing. BF16 KV cuts live KL vs HF by **1.64×** (`0.3982` → `0.2431`) and holds ground-truth ΔNLL to **`-0.00009`**.
- **31B NVFP4:** NVFP4 weights dominate total distance vs HF BF16 (`0.696` with BF16 KV vs `0.747` with FP8 KV), yet *within* the NVFP4 engine FP8 KV induces **`0.655`** KL and flips **26.9%** of top-1 tokens. Lossless BF16 KV eliminates that drift while retaining **765,952 KV tokens (2.92× 262K)** on a single GPU.
- **Not Flare-specific (Live `llama.cpp` cross-check):** On `google_gemma-4-31B-it-Q8_0.gguf`, `llama.cpp` shows `0.1947` Top-40 KL on `q8_0/q8_0` and `0.3643` on `q4_0/q4_0` (a directional damage-band match with unscaled FP8 E4M3's `0.3076` — note this compares GGUF Q8_0 *weights* against an HF BF16-weights measurement, so it is not a single-variable comparison), while `q8_0/bf16` cuts KL by **3.28×** to `0.0594`.
- **Single-GPU capacity and decode cost (`#16` + `#15` + [future PR `b970ef5`](https://github.com/rickybrent/hyperflare-recipes/commit/b970ef5a00b1bc0bfcb2f6a2140b3a5c33588f64)):** On 1× 96 GiB RTX PRO 6000 Blackwell, BF16 KV fits **401,408 tokens** (31B BF16, 1.53× 262K), **765,952 tokens** (31B NVFP4, 2.92× 262K), and **2,363,392 tokens** (26B-A4B MoE, 9.0× 262K), with only **-8.3%** (31B BF16), **-11.6%** (26B-A4B), and **-13.0%** (31B NVFP4) C1 decode overhead at 128K context — that is, BF16-KV decode vs FP8-KV decode *at the same 128K context* (each cache still decodes slower as context grows: e.g. 31B BF16 24.7 → 19.9 tok/s from 0K to 128K).

---

## 1. Live Flare Engine Quality (BF16 KV vs FP8 E4M3 KV)

![Live Flare BF16 vs FP8 KV KL Divergence](docs/figures/hero_live_flare_kl.svg)

| Model (Live Flare) | KV Cache | Mean KL | Median KL | P95 KL | P99 KL | Top-1 Agree | ΔNLL | PPL Ratio |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B-IT (BF16) | **BF16** | **0.0926** | 0.00215 | 0.293 | 2.214 | 92.63% | +0.0121 | 1.012× |
| Gemma 4 31B-IT (BF16) | FP8 E4M3 | **0.2417** | 0.01214 | 1.220 | 4.319 | 85.73% | +0.1210 | 1.129× |
| Gemma 4 26B-A4B-IT (MoE) | **BF16** | **0.2431** | 0.02207 | 1.226 | 3.441 | 82.42% | -0.0001 | 1.000× |
| Gemma 4 26B-A4B-IT (MoE) | FP8 E4M3 | **0.3982** | 0.05545 | 2.002 | 4.660 | 76.37% | -0.0169 | 0.983× |
| Gemma 4 31B-IT (NVFP4) | **BF16** | **0.6962** | 0.13277 | 3.196 | 6.939 | 71.25% | +0.4765 | 1.610× |
| Gemma 4 31B-IT (NVFP4) | FP8 E4M3 | **0.7465** | 0.14681 | 3.401 | 7.353 | 70.51% | +0.5283 | 1.696× |

### Pure In-Engine KV Drift (Same Flare Engine: BF16 KV → FP8 KV)

| Model | Weighted Mean KL (212K pos) | Weighted Top-1 | ΔNLL | Chat+Tools 8K KL (Top-1) |
| :--- | ---: | ---: | ---: | ---: |
| 31B BF16 Dense | **0.2419** | 85.66% | +0.1089 | 0.0217 (98.65%) |
| 26B-A4B MoE | **0.4010** | 76.32% | -0.0168 | 0.1329 (94.93%) |
| 31B NVFP4 Dense | **0.6548** | 73.11% | +0.0518 | 0.0738 (96.74%) |

---

## 2. Heavy-Tail Quantiles & 2K → 32K Scaling

![Heavy-Tail Quantile Anatomy](docs/figures/tail_distribution.svg)

![Context Scaling 2K to 32K](docs/figures/context_scaling_2k_32k.svg)

---

## 3. Format Ablation Bridge & Live `llama.cpp` Cross-Check

![Format Bridge and Live llama.cpp](docs/figures/format_bridge_top40_full.svg)

### HF 31B & 26B-A4B Format Ablation (2K + 8K, 80,880 Positions)

| Format | Bytes/Elem | 31B Full KL | 31B Top-40 KL | 31B Top-20 KL | 31B P95 | 31B Top-1 | 26B-A4B Full KL |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 E4M3 (K + V) | 1.00 B | **0.3609** | 0.3076 | 0.2943 | 1.576 | 87.00% | 0.6761 |
| FP8 E4M3 K / BF16 V | 1.50 B | **0.3539** | 0.2997 | 0.2863 | 1.512 | 87.53% | 0.6605 |
| BF16 K / FP8 E4M3 V | 1.50 B | **0.2006** | 0.1723 | 0.1654 | 0.552 | 91.26% | 0.4930 |
| Q8_0 (K + V, block-32) | 1.06 B | **0.1590** | 0.1388 | 0.1340 | 0.382 | 92.20% | 0.4458 |
| Q8_0 K / BF16 V | 1.53 B | **0.1508** | 0.1315 | 0.1259 | 0.343 | 92.79% | 0.4279 |

### Live `llama.cpp` Cross-Check (`1.0.0-dev (build 12521, commit 6f311d7ad)`, `google_gemma-4-31B-it-Q8_0.gguf`, 768 Decode Steps)

| KV Config (vs `bf16/bf16`) | Top-40 Mean KL | Top-40 Median | Top-40 P95 | Top-20 Mean KL | Top-1 Agree | Chat+Tools 8K |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q8_0/bf16` | **0.0594** | 0.00232 | 0.163 | 0.0555 | 94.01% | 0.0007 (100.0%) |
| `q8_0/q8_0` | **0.1947** | 0.00787 | 0.927 | 0.1854 | 88.02% | 0.0010 (100.0%) |
| `q4_0/q4_0` | **0.3643** | 0.03318 | 1.774 | 0.3502 | 80.08% | 0.0250 (95.3%) |

Note on the `q8_0/bf16` variant: this `llama.cpp` build has no FlashAttention *vector* kernel compiled for `q8_0`+`bf16` K/V types (`ggml_cuda_flash_attn_ext_vec` warning, preserved in `server_notes`), so that variant computes attention through an f16-converted path. The KV *buffers* remain `q8_0` K / `bf16` V — the KL above measures stored-cache quantization error — but the `q8_0/bf16` row reflects a dequantizing attention path rather than a native `q8_0-bf16` kernel.

---

## 4. Single-GPU Capacity, Throughput & MTP Parity

![Capacity and Decode Throughput](docs/figures/capacity_throughput_pareto.svg)

| Model | KV | KV Tokens (×262K) | Snap Slots | Prefill 8K / 32K (tok/s) | C1 0K | C1 32K | C1 128K | C2 32K |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31B BF16 | BF16 | 401,408 (1.53×) | 38 | 3,744 / 2,866 | 24.7 | 23.1 | **19.9** | 43.5 |
| 31B BF16 | FP8 | 857,088 (3.27×) | 82 | 4,018 / 3,137 | 24.7 | 23.7 | **21.7** | 45.8 |
| 26B-A4B MoE | BF16 | 2,363,392 (9.02×) | 227 | 16,528 / 11,849 | 138.3 | 123.2 | **95.7** | 201.7 |
| 26B-A4B MoE | FP8 | 4,786,176 (18.26×) | 461 | 17,935 / 13,261 | 139.0 | 128.9 | **108.2** | 219.5 |
| 31B NVFP4 | BF16 | 765,952 (2.92×) | 73 | 5,893 / 4,009 | 43.5 | 39.0 | **30.8** | 70.8 |
| 31B NVFP4 | FP8 | 1,586,176 (6.05×) | 153 | 6,380 / 4,531 | 44.0 | 41.0 | **35.4** | 77.4 |

All **5/5 MTP serving parity checks** on `nvidia/Gemma-4-31B-IT-NVFP4` + `--kv-cache-dtype bf16` pass (short greedy, multi-turn prefix reuse, 3,672-token wraparound sliding snapshot, 54,492-token needle, and **168,231-token** needle retrieval).

---

## 5. Per-Domain Sensitivity (8 Open-License 2026 Tracks)

![Per-Domain Sensitivity Heatmap](docs/figures/by_corpus_heatmap.svg)

See [`corpus/manifest.json`](corpus/manifest.json) and [`environment.json`](environment.json) for full licensing, URLs, SHA-256 hashes, and exact reproduction details.
