# Gemma 4 KV Cache Precision in Flare — Highlights (Discord-Ready)

Ran a full live-engine A/B study of **BF16 KV vs default FP8 E4M3 KV** across all three Gemma 4 models in Flare (`#484` + `#16` + `#15` + `PR 5 --kv-cache-dtype bf16`) on 211,692 scored token positions (8 clean open-license 2026 domains, 2K–32K), plus an HF format bridge (Full / LocalBench Top-40 / Top-20) and a live `llama.cpp` cross-check:

- **31B BF16 Dense (Live Flare vs HF BF16):** `--kv-cache-dtype bf16` cuts mean KL by **2.61×** (`0.242` → `0.093`), **median KL by 5.64×**, and **P95 KL by 4.16×** (`1.22` → `0.29`), halving top-1 flips (`85.7%` → `92.6%`) and eliminating 32K NLL drift (`+0.161` / `+17.5%` PPL → `+0.011`).
- **26B-A4B MoE & 31B NVFP4:** MoE top-k routing amplifies pure KV drift **1.66×** (`0.401` in-engine KL); NVFP4 activations amplify pure in-engine KV drift **2.71×** (`0.655` KL, flipping 26.9% of top-1 tokens!).
- **Not a Flare bug (`llama.cpp` cross-check):** Live `llama.cpp` on 31B `Q8_0` GGUF shows `0.195` Top-40 KL on `q8_0/q8_0` and `0.364` on `q4_0/q4_0` (same damage band as unscaled FP8 E4M3's `0.308`), while `q8_0/bf16` cuts it **3.28×** to `0.059` (`94.0%` Top-1). In unscaled E4M3, **K** causes ~98% of the damage; in block-scaled Q8_0, **V** causes most of the damage.
- **Why BF16 KV is basically free now on 1× 96 GiB GPU (`#16` + `#15`):**
  - **31B BF16:** `401K` KV tokens (`1.53×` 262K) · C1 decode `24.7 → 19.9 tok/s` at 0K–128K (**-8.3%** vs FP8 at 128K)
  - **26B-A4B MoE:** `2.36M` KV tokens (`9.0×` 262K) · C1 decode `138.3 → 95.7 tok/s` (**-11.6%** at 128K)
  - **31B NVFP4:** `765K` KV tokens (`2.92×` 262K) · C1 decode `43.5 → 30.8 tok/s` (**-13.0%** at 128K) + **5/5 MTP parity** including **168K needle retrieval**!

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

**PR stack validated:** `hyperflare-inference` `#484` (BF16 KV runtime) + `#483` (vision) · `hyperflare-recipes` `#16` (sliding-window VRAM fix) + `#14` + `#15` (`wide_paged_decode` BF16 tactics) + draft `PR 4` & `PR 5` (`--kv-cache-dtype bf16`).
