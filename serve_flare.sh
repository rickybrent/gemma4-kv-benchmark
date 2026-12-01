#!/usr/bin/env bash
# Launch the live A/B servers consumed by scripts/eval_flare_live.py
# (ports 18000 = BF16 KV, 18001 = FP8 KV) and document the llama.cpp cross-check
# (port 18002, launched internally by scripts/eval_llamacpp.py --mode run-all).
#
# How the A/B works
# -----------------
# The KV precision is a *prepare-time* recipe parameter, not a runtime flag:
#   future PR (b970ef5): https://github.com/rickybrent/hyperflare-recipes/commit/b970ef5a00b1bc0bfcb2f6a2140b3a5c33588f64
#   "Add --kv-cache-dtype bf16 support for Gemma 4 circular sliding and paged global KV"
#   (carried on the benchmark's integration branch as e8c6306, inside
#    recipes/gemma4-v041-integration @ ef4c71eb)
# exports each model twice - once with the default FP8 E4M3 KV cache and once with
# `--kv-cache-dtype bf16` - producing two package directories with identical weights,
# graphs, and vocabs; only the KV dtype in the deployment manifest differs.
# eval_flare_live.py then scores both servers on identical corpora and prompts.
#
# Repro note: the exact prepare commands from the 2026-11-28 benchmark session were
# not logged. Before re-running, verify the prepare invocation against the recipes
# branch above (marked VERIFY below) and record it here.
set -euo pipefail

FLARE_BIN="${FLARE_BIN:-$HOME/.local/bin/flare}"
PKG_ROOT="$HOME/flare/packages/models"

# Package directories used on 2026-11-28 (single-GPU TP1 exports; pick the exact
# snapshot from environment.json -> repos + models):
#   google/gemma-4-31B-it        gb202-tp1-202611090936 (BF16 dense)
#   nvidia/Gemma-4-31B-IT-NVFP4  gb202-tp1-*            (NVFP4 dense)
#   google/gemma-4-26B-A4B-it    see ~/flare/packages/models
#
# 1. Prepare the two KV variants of each model (VERIFY against recipes branch):
#    fp8  (default):  <recipes prepare CLI> ... --kv-cache-dtype fp8
#    bf16:            <recipes prepare CLI> ... --kv-cache-dtype bf16
#
# 2. Serve the pair and run the A/B harness:
serve() { # serve <package_dir> <port> <gpu>
    "$FLARE_BIN" run "$1" --port "$2" --gpus "$3" --max-concurrency 4
}

# Example (31B BF16 dense — use two separate 96 GiB GPUs concurrently, or run sequentially on 1 GPU):
#   serve "$PKG_ROOT/google_2Fgemma-4-31B-it/<bf16-kv-pkg>" 18000 0 &
#   serve "$PKG_ROOT/google_2Fgemma-4-31B-it/<fp8-kv-pkg>"  18001 1 &
#   sleep 20
#   python3 scripts/eval_flare_live.py --tag gemma4_31b_bf16 \
#       --bf16-url http://127.0.0.1:18000 --fp8-url http://127.0.0.1:18001
# MTP parity (NVFP4 + BF16 KV):
#   python3 scripts/eval_flare_live.py --tag gemma4_31b_nvfp4 --mode mtp-parity \
#       --bf16-url http://127.0.0.1:18000
#
# 3. llama.cpp cross-check (self-launching; GPU 1, port 18002):
#   python3 scripts/eval_llamacpp.py --mode run-all --gpu 1
#
# 4. Score live logprobs against exact HF BF16 and rebuild all outputs:
#   python3 scripts/eval_hf_bridge.py --model 31b \
#       --flare-tags gemma4_31b_bf16 gemma4_31b_nvfp4 --run-bridge
#   python3 scripts/eval_hf_bridge.py --model 26b_a4b \
#       --flare-tags gemma4_26b_a4b --run-bridge
#   python3 scripts/build_report.py
#
# 5. Capacity numbers in results/capacity_summary.json were read off the live
#    servers during the 2026-11-28 session (loaded_gib / cache_gib / kv_tokens /
#    snapshot_slots at --max-concurrency 4); there is no committed script for
#    that collection step yet.
