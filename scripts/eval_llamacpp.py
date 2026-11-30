#!/usr/bin/env python3
"""Focused live llama.cpp KV-cache cross-check (bf16/bf16 vs q8_0/q8_0 vs q8_0/bf16).

Queries a live llama-server (/completion with cache_prompt=true, n_predict=1, n_probs=40)
on exact integer token IDs across all 8 corpus domains (1.6K and 4.6K contexts, 768 total
teacher-forced KV-reading decode positions), then computes Top-40 (LocalBench) and Top-20
(Flare-aligned) KL divergence and Top-1 agreement relative to llama.cpp's own bf16/bf16 KV
baseline on identical Q8_0 GGUF weights.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "corpus"
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"

DEFAULT_LLAMA_SERVER = "/home/ricky/.opt/textllm/llama.cpp/build/bin/llama-server"
DEFAULT_GGUF = (
    "/opt/textllm/cache/huggingface/hub/"
    "models--bartowski--google_gemma-4-31B-it-GGUF/snapshots/"
    "619aca7589c72be65dd968de8602ad23d68b5c14/google_gemma-4-31B-it-Q8_0.gguf"
)

VARIANTS = [
    ("bf16_bf16", "bf16", "bf16"),
    ("q8_0_q8_0", "q8_0", "q8_0"),
    ("q8_0_bf16", "q8_0", "bf16"),
    ("q4_0_q4_0", "q4_0", "q4_0"),
]

SPECS = [
    ("fiction_scifi_8k", 1600, 64),
    ("fiction_dialogue_8k", 1600, 64),
    ("fiction_modern_8k", 1600, 64),
    ("technical_8k", 1600, 64),
    ("code_8k", 1600, 64),
    ("japanese_8k", 1600, 64),
    ("russian_8k", 1600, 64),
    ("chat_tools_8k", 1600, 64),
    ("fiction_scifi_8k", 4600, 64),
    ("fiction_dialogue_8k", 4600, 64),
    ("code_8k", 4600, 64),
    ("technical_8k", 4600, 64),
]


def post_json(url: str, payload: dict, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_variant(base_url: str, variant: str) -> pathlib.Path:
    sequences = json.loads((CORPUS_DIR / "sequences.json").read_text(encoding="utf-8"))["sequences"]
    by_id = {s["id"]: s for s in sequences}

    # Note: llama.cpp /completion expects prompt without duplicate BOS if it auto-adds BOS,
    # OR with raw token array where BOS (2) is kept as-is (llama.cpp does NOT add BOS to token arrays).
    out = {"variant": variant, "url": base_url, "tracks": {}}
    for sid, pref_len, n_steps in SPECS:
        toks = by_id[sid]["tokens"]
        prefix = toks[:pref_len]
        gold = toks[pref_len : pref_len + n_steps]
        rows = []
        t0 = time.perf_counter()
        for i in range(n_steps):
            resp = post_json(
                f"{base_url}/completion",
                {
                    "prompt": prefix + gold[:i],
                    "n_predict": 1,
                    "temperature": 0.0,
                    "n_probs": 40,
                    "post_sampling_probs": False,
                    "cache_prompt": True,
                },
            )
            entry = resp["completion_probabilities"][0]
            probs = entry.get("top_logprobs") or entry.get("probs") or []
            # llama-server returns [{"id": int, "token": str, "logprob": float}, ...]
            top_ids = [int(p["id"]) for p in probs]
            if "logprob" in probs[0]:
                top_lps = [float(p["logprob"]) for p in probs]
            else:
                top_lps = [math.log(max(float(p["prob"]), 1e-30)) for p in probs]
            rows.append({
                "pos": i,
                "gold_id": gold[i],
                "chosen_id": top_ids[0],
                "top_ids": top_ids,
                "top_lps": top_lps,
            })
        key = f"{sid}_at_{pref_len}"
        out["tracks"][key] = {
            "category": by_id[sid]["category"],
            "prefix_len": pref_len,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "rows": rows,
        }
        print(f"  [llama.cpp {variant:10s}] {key:28s}: {n_steps} steps in {time.perf_counter()-t0:.1f}s", flush=True)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"llamacpp_{variant}.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved llama.cpp {variant} raw logprobs to {out_path}", flush=True)
    return out_path


def summarize_dist(arr: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }


def score_against_ref(ref_path: pathlib.Path, cand_paths: dict[str, pathlib.Path], out_path: pathlib.Path) -> None:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    report = {"ref_variant": ref["variant"], "variants": {}}

    for vname, cpath in cand_paths.items():
        cand = json.loads(cpath.read_text(encoding="utf-8"))
        per_track = {}
        all_k40, all_k20 = [], []
        tot_t1, tot_n = 0, 0

        for key, rtrack in ref["tracks"].items():
            ctrack = cand["tracks"][key]
            k40s, k20s = [], []
            t1 = 0
            for rrow, crow in zip(rtrack["rows"], ctrack["rows"]):
                if rrow["chosen_id"] == crow["chosen_id"]:
                    t1 += 1
                c_map = {tid: lp for tid, lp in zip(crow["top_ids"], crow["top_lps"])}
                floor_lp = min(c_map.values()) if c_map else -30.0

                for k, dst in ((40, k40s), (20, k20s)):
                    r_ids = rrow["top_ids"][:k]
                    r_lps = np.array(rrow["top_lps"][:k], dtype=np.float64)
                    p = np.exp(r_lps - np.max(r_lps))
                    p /= np.sum(p)
                    c_lps = np.array([c_map.get(tid, floor_lp) for tid in r_ids], dtype=np.float64)
                    q = np.exp(c_lps - np.max(c_lps))
                    q /= np.sum(q)
                    dst.append(float(np.sum(p * np.log(np.clip(p, 1e-12, 1.0) / np.clip(q, 1e-12, 1.0)))))

            a40, a20 = np.array(k40s), np.array(k20s)
            all_k40.append(a40)
            all_k20.append(a20)
            n = len(rtrack["rows"])
            tot_t1 += t1
            tot_n += n
            per_track[key] = {
                "category": rtrack["category"],
                "prefix_len": rtrack["prefix_len"],
                "positions": n,
                "top1_agree": t1 / n,
                "kl_top40": summarize_dist(a40),
                "kl_top20": summarize_dist(a20),
            }

        c40 = np.concatenate(all_k40)
        c20 = np.concatenate(all_k20)
        report["variants"][vname] = {
            "aggregate": {
                "positions": tot_n,
                "top1_agree": tot_t1 / tot_n,
                "kl_top40": summarize_dist(c40),
                "kl_top20": summarize_dist(c20),
            },
            "per_track": per_track,
        }
        print(
            f"[llama.cpp {vname:10s} vs {ref['variant']}] "
            f"Top-40 KL={np.mean(c40):.5f} (med={np.median(c40):.5f}, p95={np.quantile(c40, 0.95):.5f}) | "
            f"Top-20 KL={np.mean(c20):.5f} | Top-1={tot_t1/tot_n*100:.2f}%",
            flush=True,
        )

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved llama.cpp cross-check summary to {out_path}", flush=True)


def wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def run_all(server_bin: str, gguf_path: str, port: int, gpu: str) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu

    server_notes: dict[str, list[str]] = {}
    for vname, ctk, ctv in VARIANTS:
        log_path = RAW_DIR / f"llamacpp_{vname}.log"
        cmd = [
            server_bin,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--model", gguf_path,
            "--n-gpu-layers", "999",
            "--ctx-size", "8192",
            "--parallel", "1",
            "--batch-size", "4096",
            "--ubatch-size", "2048",
            "--flash-attn", "on",
            "--cache-type-k", ctk,
            "--cache-type-v", ctv,
        ]
        print(f"\n=== Launching llama-server ({vname}: K={ctk}, V={ctv}) on GPU {gpu} ===", flush=True)
        with log_path.open("w", encoding="utf-8") as logf:
            proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
            try:
                wait_for_health(base_url, proc)
                print(f"  llama-server healthy on {base_url}", flush=True)
                collect_variant(base_url, vname)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        # Extract KV cache & Hadamard lines from server log
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        interesting = [
            ln.strip() for ln in lines
            if any(k in ln.lower() for k in ("kv_cache", "hadamard", "rotat", "cache_type", "kv buffer", "flash_attn_ext_vec", "kv_unified", "cache size"))
        ]
        server_notes[vname] = interesting[:20]

    cands = {}
    for vname, _, _ in VARIANTS:
        if vname == "bf16_bf16":
            continue
        p = RAW_DIR / f"llamacpp_{vname}.json"
        if p.exists():
            cands[vname] = p
    out_path = RESULTS_DIR / "llamacpp_31b_crosscheck.json"
    score_against_ref(RAW_DIR / "llamacpp_bf16_bf16.json", cands, out_path)
    # Attach server notes
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    rep["gguf_file"] = pathlib.Path(gguf_path).name
    rep["server_notes"] = server_notes
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect", "score", "run-all"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18002")
    ap.add_argument("--port", type=int, default=18002)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--server-bin", default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--variant", default="bf16_bf16")
    args = ap.parse_args()

    if args.mode == "run-all":
        run_all(args.server_bin, args.gguf, args.port, args.gpu)
    elif args.mode == "collect":
        collect_variant(args.url, args.variant)
    else:
        cands = {}
        for v in ("q8_0_q8_0", "q8_0_bf16", "q4_0_q4_0"):
            p = RAW_DIR / f"llamacpp_{v}.json"
            if p.exists():
                cands[v] = p
        score_against_ref(RAW_DIR / "llamacpp_bf16_bf16.json", cands, RESULTS_DIR / "llamacpp_31b_crosscheck.json")


if __name__ == "__main__":
    main()
