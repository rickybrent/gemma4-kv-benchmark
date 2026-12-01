# Gemma 4 KV Cache Precision Benchmark (Flare Inference)

A self-contained, 100% open-license empirical benchmark evaluating lossless **BF16 KV** (`--kv-cache-dtype bf16`) vs default **FP8 E4M3 KV** across live **Flare Inference** engines (`google/gemma-4-31B-it`, `google/gemma-4-26B-A4B-it`, and `nvidia/Gemma-4-31B-IT-NVFP4`), anchored against HuggingFace BF16 reference logits, a 6-format ablation bridge (Full-Vocab / LocalBench Top-40 / Flare Top-20), and a live `llama.cpp` cross-check.

## Quick Links

- **Interactive Web Report (GitHub Pages):** [`docs/index.html`](docs/index.html)
- **Full Markdown Report:** [`REPORT.md`](REPORT.md)
- **Environment & Git SHAs:** [`environment.json`](environment.json)
- **Open-License Corpus Manifest:** [`corpus/manifest.json`](corpus/manifest.json)

A Discord-ready highlights file (`DISCORD_HIGHLIGHTS.md`) is generated locally by `scripts/build_report.py` but is not tracked in the repository.

## TL;DR

- **31B BF16 Quality:** BF16 KV cuts mean KL vs HF BF16 by **2.61×** (`0.2417` → `0.0926`), P95 KL by **4.16×** (`1.220` → `0.293`), and 32K ΔNLL from `+0.161` (+17.5% PPL) to `+0.011` (+1.1% PPL).
- **26B-A4B MoE & 31B NVFP4:** MoE routing amplifies pure KV drift **1.66×**; NVFP4 activations amplify pure in-engine KV drift **2.71×** (flipping 26.9% of top-1 tokens).
- **Single-GPU Capacity (`#16` + `#15` + [future PR `b970ef5`](https://github.com/rickybrent/hyperflare-recipes/commit/b970ef5a00b1bc0bfcb2f6a2140b3a5c33588f64)):** Lossless BF16 KV fits **401K** tokens (31B BF16), **765K** tokens (31B NVFP4), and **2.36M** tokens (26B-A4B MoE) on 1× 96 GiB RTX PRO 6000 Blackwell at only **8.3%–13.0%** C1 decode overhead vs FP8 KV at the same 128K context.

## License

The benchmark code, reports, and web report are CC0 — see [`LICENSE`](LICENSE). The corpus files keep their own licenses, recorded per file in [`corpus/manifest.json`](corpus/manifest.json).

## Publishing to GitHub Pages

1. Initialize and push this directory as a GitHub repository.
2. In **Settings → Pages**, set **Source = Deploy from a branch**, **Branch = `main`**, **Folder = `/docs`**.
3. `docs/index.html`, `docs/style.css`, and `docs/figures/*.svg` have zero external CDN dependencies and render identically offline or on GitHub Pages.

## Reproducing the Live A/B

`scripts/serve_flare.sh` documents how the two live servers were launched per model (the KV precision is a *prepare-time* recipe parameter: `--kv-cache-dtype bf16` vs default FP8, from recipes branch `recipes/gemma4-v041-integration` @ `ef4c71eb`, commit `e8c6306`), plus the llama.cpp cross-check command. `results/capacity_summary.json` (loaded/cache GiB, KV tokens, snapshot slots) was read off the live servers during the 2026-11-28 session; that collection step has no committed script yet.

## Regenerating Charts & Reports

```bash
python3 scripts/build_report.py
```
