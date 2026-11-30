#!/usr/bin/env python3
"""Live Flare Inference KV-cache precision & performance evaluation harness.

Collects:
  1. Prompt-logprobs (top-20 + exact ground-truth target token logprob/rank) across all
     20 corpus sequences (2K, 8K, 32K = 211,692 scored positions) from BF16-KV and FP8-KV servers.
  2. In-engine BF16-KV vs FP8-KV comparison (Top-20 KL, exact NLL/PPL delta, Top-1 agreement).
  3. Decode-path teacher-forced top-20 logprobs (64 prefix-cached 1-token steps after 1.6K and 4.6K
     contexts, strictly exercising PreparedWindowAttention + PreparedWidePagedDecode).
  4. Free-running greedy 128-token continuations (for exact match vs HF BF16).
  5. Prefill (8K/16K/32K) and decode (0K/16K/32K/64K/128K C1 + 0K/16K/32K C2) throughput A/B.
  6. Optional MTP serving parity suite (--mode mtp-parity).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "corpus"
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
TOP_K = 20
WARMUP = 64


def post_json(url: str, payload: dict, timeout: float = 600.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_model_id(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=30.0) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["id"]


def parse_token_key(key: str) -> int:
    if key.startswith("token_id:"):
        return int(key.split(":", 1)[1])
    return int(key)


def extract_prompt_logprobs_arrays(tokens: list[int], prompt_lps: list[dict | None]) -> dict[str, np.ndarray]:
    """Convert Helios prompt_logprobs list into compact NumPy arrays for positions [1..L-1]."""
    assert len(prompt_lps) == len(tokens), f"len mismatch: {len(prompt_lps)} vs {len(tokens)}"
    n = len(tokens) - 1
    top_ids = np.full((n, TOP_K), -1, dtype=np.int32)
    top_lps = np.full((n, TOP_K), -9999.0, dtype=np.float32)
    target_ids = np.array(tokens[1:], dtype=np.int32)
    target_lps = np.full((n,), -9999.0, dtype=np.float32)
    target_ranks = np.full((n,), -1, dtype=np.int32)

    for idx in range(n):
        entry = prompt_lps[idx + 1]
        if not entry:
            continue
        tid_str = str(tokens[idx + 1])
        if tid_str in entry:
            target_lps[idx] = float(entry[tid_str]["logprob"])
            target_ranks[idx] = int(entry[tid_str]["rank"])
        # Sort entries by (rank, -logprob) to take exact top-20
        items = sorted(
            ((int(k), float(v["logprob"]), int(v["rank"])) for k, v in entry.items()),
            key=lambda x: (x[2], -x[1]),
        )[:TOP_K]
        for j, (kid, lp, _rk) in enumerate(items):
            top_ids[idx, j] = kid
            top_lps[idx, j] = lp

    return {
        "top_ids": top_ids,
        "top_lps": top_lps,
        "target_ids": target_ids,
        "target_lps": target_lps,
        "target_ranks": target_ranks,
    }


def compute_top20_kl_pair(ref: dict[str, np.ndarray], cand: dict[str, np.ndarray], start: int = WARMUP) -> dict:
    """Compute D_KL(P_ref || P_cand) over ref's renormalized top-20 support, exact NLL delta, and top-1 agree."""
    r_ids = ref["top_ids"][start:]
    r_lps = ref["top_lps"][start:].astype(np.float64)
    c_ids = cand["top_ids"][start:]
    c_lps = cand["top_lps"][start:].astype(np.float64)
    r_tgt = ref["target_lps"][start:].astype(np.float64)
    c_tgt = cand["target_lps"][start:].astype(np.float64)

    n = r_ids.shape[0]
    kls = np.empty(n, dtype=np.float64)
    top1_match = (r_ids[:, 0] == c_ids[:, 0])
    missing = 0

    for i in range(n):
        c_map = {int(c_ids[i, j]): float(c_lps[i, j]) for j in range(TOP_K) if c_ids[i, j] >= 0}
        floor_lp = min(c_map.values()) if c_map else -30.0
        rl = r_lps[i]
        rl_max = np.max(rl)
        p = np.exp(rl - rl_max)
        p /= np.sum(p)

        cl = np.empty(TOP_K, dtype=np.float64)
        for j in range(TOP_K):
            tid = int(r_ids[i, j])
            if tid in c_map:
                cl[j] = c_map[tid]
            else:
                missing += 1
                cl[j] = floor_lp
        cl_max = np.max(cl)
        q = np.exp(cl - cl_max)
        q /= np.sum(q)
        kls[i] = float(np.sum(p * np.log(np.clip(p, 1e-12, 1.0) / np.clip(q, 1e-12, 1.0))))

    ref_nll = float(-np.mean(r_tgt))
    cand_nll = float(-np.mean(c_tgt))
    return {
        "positions": int(n),
        "mean_kl_top20": float(np.mean(kls)),
        "median_kl_top20": float(np.median(kls)),
        "p95_kl_top20": float(np.quantile(kls, 0.95)),
        "p99_kl_top20": float(np.quantile(kls, 0.99)),
        "max_kl_top20": float(np.max(kls)),
        "top1_agree": float(np.mean(top1_match)),
        "ref_nll": ref_nll,
        "cand_nll": cand_nll,
        "nll_delta": cand_nll - ref_nll,
        "ref_ppl": float(math.exp(min(ref_nll, 20.0))),
        "cand_ppl": float(math.exp(min(cand_nll, 20.0))),
        "ppl_ratio": float(math.exp(min(cand_nll - ref_nll, 20.0))),
        "tgt_lp_mae": float(np.mean(np.abs(r_tgt - c_tgt))),
        "top20_missing_hits": int(missing),
    }


def collect_prompt_logprobs(base_url: str, model_id: str, sequences: list[dict], out_npz: pathlib.Path, label: str) -> dict[str, dict[str, np.ndarray]]:
    """Query prompt_logprobs=20 on all corpus sequences and save compact .npz."""
    arrays = {}
    flat_save = {}
    for seq in sequences:
        sid = seq["id"]
        toks = seq["tokens"]
        t0 = time.perf_counter()
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model_id,
                "prompt": toks,
                "max_tokens": 0,
                "temperature": 0.0,
                "prompt_logprobs": TOP_K,
                "return_tokens_as_token_ids": True,
            },
            timeout=600.0,
        )
        dt = time.perf_counter() - t0
        plp = resp["choices"][0]["prompt_logprobs"]
        arr = extract_prompt_logprobs_arrays(toks, plp)
        arrays[sid] = arr
        for k, v in arr.items():
            flat_save[f"{sid}__{k}"] = v
        mean_nll = float(-np.mean(arr["target_lps"][WARMUP:]))
        print(f"  [{label}] prompt_logprobs {sid:22s} ({len(toks):5d} tok) {dt:5.2f}s  NLL={mean_nll:.4f} (PPL={math.exp(mean_nll):.2f})", flush=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **flat_save)
    return arrays


def collect_decode_and_greedy(base_url: str, model_id: str, sequences: list[dict], label: str) -> dict:
    """Collect decode-path teacher-forced top-20 logprobs (strictly reading KV cache) and greedy 128-tok outputs."""
    by_id = {s["id"]: s for s in sequences}
    decode_specs = [
        ("fiction_scifi_8k", 1600, 64),
        ("code_8k", 1600, 64),
        ("fiction_dialogue_8k", 4600, 64),
        ("technical_8k", 4600, 64),
    ]
    decode_out = {}
    for sid, pref_len, n_steps in decode_specs:
        toks = by_id[sid]["tokens"]
        prefix = toks[:pref_len]
        gold = toks[pref_len : pref_len + n_steps]
        rows = []
        hits = 0
        for i in range(n_steps):
            resp = post_json(
                f"{base_url}/v1/completions",
                {
                    "model": model_id,
                    "prompt": prefix + gold[:i],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": TOP_K,
                    "return_tokens_as_token_ids": True,
                },
            )
            lp = resp["choices"][0]["logprobs"]
            chosen = parse_token_key(lp["tokens"][0])
            top_map = {str(parse_token_key(k)): float(v) for k, v in lp["top_logprobs"][0].items()}
            cached = resp.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
            if i > 0 and cached > 0:
                hits += 1
            rows.append({"pos": i, "gold_id": gold[i], "chosen_id": chosen, "top_logprobs": top_map, "cached": cached})
        key = f"{sid}_at_{pref_len}"
        decode_out[key] = {"prefix_len": pref_len, "gold": gold, "rows": rows, "cache_hits": hits}
        print(f"  [{label}] decode_tf {key:28s}: {n_steps} steps ({hits}/{n_steps-1} prefix cache hits)", flush=True)

    greedy_specs = [
        ("fiction_scifi_8k", 1600),
        ("fiction_dialogue_8k", 1600),
        ("code_8k", 4600),
        ("chat_tools_8k", 1600),
    ]
    greedy_out = {}
    for sid, pref_len in greedy_specs:
        toks = by_id[sid]["tokens"][:pref_len]
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model_id,
                "prompt": toks,
                "max_tokens": 128,
                "temperature": 0.0,
                "logprobs": 5,
                "return_tokens_as_token_ids": True,
            },
        )
        lp = resp["choices"][0]["logprobs"]
        gen_ids = [parse_token_key(k) for k in lp["tokens"]]
        key = f"{sid}_at_{pref_len}"
        greedy_out[key] = {
            "prompt_len": pref_len,
            "generated_ids": gen_ids,
            "finish_reason": resp["choices"][0]["finish_reason"],
            "usage": resp.get("usage", {}),
        }
        print(f"  [{label}] greedy128 {key:28s}: {len(gen_ids)} tok ({resp['choices'][0]['finish_reason']})", flush=True)

    return {"decode_tf": decode_out, "greedy": greedy_out}


def bench_throughput(base_url: str, model_id: str, sequences: list[dict], label: str, max_ctx_k: int = 128) -> dict:
    """Measure prefill (8K/16K/32K) and decode (0K/16K/32K/64K/128K C1 + 0K/16K/32K C2) using continuous real prose."""
    # Pull long continuous real prose from fiction_scifi & fiction_dialogue so decode never trips synthetic EOS!
    by_id = {s["id"]: s for s in sequences}
    base_prose_a = by_id["fiction_scifi_32k"]["tokens"][1:]
    base_prose_b = by_id["fiction_dialogue_32k"]["tokens"][1:]
    # Repeat with unique non-BOS prefix marker so every context length bypasses prefix cache cleanly
    def make_prose_prompt(length: int, stream_idx: int, salt_tok: int) -> list[int]:
        src = base_prose_a if stream_idx == 0 else base_prose_b
        out = [2, salt_tok]
        while len(out) < length:
            out.extend(src)
        return out[:length]

    # Warmup
    post_json(f"{base_url}/v1/completions", {"model": model_id, "prompt": [2, 100, 200, 300], "max_tokens": 8, "temperature": 0.0})

    prefill = {}
    for idx, ctx_k in enumerate([8, 16, 32]):
        n_tok = ctx_k * 1024
        toks = make_prose_prompt(n_tok, 0, salt_tok=9001 + idx)
        t0 = time.perf_counter()
        resp = post_json(f"{base_url}/v1/completions", {"model": model_id, "prompt": toks, "max_tokens": 1, "temperature": 0.0})
        dt = time.perf_counter() - t0
        cached = resp.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
        prefill[f"{ctx_k}k"] = {"tokens": n_tok, "cached": cached, "elapsed_s": round(dt, 4), "tok_per_s": round(n_tok / dt, 1)}
        print(f"  [{label}] prefill {ctx_k:2d}K: {n_tok / dt:7.1f} tok/s ({dt:.3f}s, cached={cached})", flush=True)

    decode = {}
    gen_n = 128
    ctx_plan = [(0, [1, 2]), (16, [1, 2]), (32, [1, 2]), (64, [1]), (128, [1])]
    for ctx_k, concs in ctx_plan:
        if ctx_k > max_ctx_k:
            continue
        n_tok = 64 if ctx_k == 0 else ctx_k * 1024
        for conc in concs:
            prompts = [make_prose_prompt(n_tok, c, salt_tok=9200 + ctx_k * 10 + c) for c in range(conc)]
            # Prime prefix cache so timing isolates pure decode!
            for p in prompts:
                post_json(f"{base_url}/v1/completions", {"model": model_id, "prompt": p, "max_tokens": 1, "temperature": 0.0})
            run_prompts = [p + [506] for p in prompts]  # append ' the' token (mid-sentence, avoids immediate EOS)

            def run_one(p):
                t_s = time.perf_counter()
                r = post_json(f"{base_url}/v1/completions", {"model": model_id, "prompt": p, "max_tokens": gen_n, "temperature": 0.0, "ignore_eos": True})
                return time.perf_counter() - t_s, r.get("usage", {})

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                outs = list(ex.map(run_one, run_prompts))
            wall = time.perf_counter() - t0
            total_gen = sum(u.get("completion_tokens", 0) for _, u in outs)
            cached_list = [u.get("prompt_tokens_details", {}).get("cached_tokens", 0) for _, u in outs]
            key = f"{ctx_k}k_c{conc}"
            decode[key] = {
                "context_tokens": n_tok,
                "concurrency": conc,
                "total_gen_tokens": total_gen,
                "cached_tokens": cached_list,
                "wall_s": round(wall, 4),
                "agg_tok_per_s": round(total_gen / wall, 1),
                "per_req_tok_per_s": round((total_gen / conc) / wall, 1),
            }
            print(
                f"  [{label}] decode {ctx_k:3d}K C{conc}: agg={total_gen / wall:6.1f} tok/s "
                f"(per-req={(total_gen / conc) / wall:5.1f}, gen={total_gen}, cached={cached_list})",
                flush=True,
            )
    return {"prefill": prefill, "decode": decode}


def run_mtp_parity(bf16_url: str, out_path: pathlib.Path) -> None:
    model_id = get_model_id(bf16_url)
    print(f"\n=== BF16-KV MTP Serving Parity ({bf16_url}, {model_id}) ===", flush=True)
    res = {}

    # 1. Short greedy
    r1 = post_json(
        f"{bf16_url}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Compute 29 * 17. Reply with just the number."}],
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    a1 = r1["choices"][0]["message"]["content"].strip()
    assert "493" in a1, f"Expected 493, got {a1!r}"
    res["short_greedy"] = {"answer": a1, "usage": r1["usage"]}
    print(f"  1. Short greedy: {a1!r}", flush=True)

    # 2. Multi-turn prefix reuse
    m1 = [
        {"role": "system", "content": "Remember the telemetry key: COBALT-9184."},
        {"role": "user", "content": "Reply READY."},
    ]
    t1 = post_json(
        f"{bf16_url}/v1/chat/completions",
        {"model": model_id, "messages": m1, "temperature": 0.0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False}},
    )
    m2 = m1 + [{"role": "assistant", "content": t1["choices"][0]["message"]["content"]}, {"role": "user", "content": "Repeat the telemetry key."}]
    t2 = post_json(
        f"{bf16_url}/v1/chat/completions",
        {"model": model_id, "messages": m2, "temperature": 0.0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}},
    )
    a2 = t2["choices"][0]["message"]["content"].strip()
    c2 = t2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    assert "COBALT-9184" in a2, f"Expected COBALT-9184, got {a2!r}"
    res["multi_turn"] = {"answer": a2, "cached_tokens": c2}
    print(f"  2. Multi-turn: {a2!r} (cached={c2})", flush=True)

    # 3. >3.5K wraparound snapshot/restore
    filler = "".join(f"[Row {i:04d}] Sensor bus telemetry nominal across channel group delta-sigma.\n" for i in range(180))
    doc = "EARLY_TAG: TITAN-44219.\n" + filler + "LATE_TAG: QUARTZ-77301.\n"
    m_snap = [{"role": "user", "content": doc + "\nAcknowledge with OK."}]
    rs = post_json(
        f"{bf16_url}/v1/chat/completions",
        {"model": model_id, "messages": m_snap, "temperature": 0.0, "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}},
    )
    rr = post_json(
        f"{bf16_url}/v1/chat/completions",
        {
            "model": model_id,
            "messages": m_snap + [{"role": "assistant", "content": rs["choices"][0]["message"]["content"]}, {"role": "user", "content": "State both EARLY_TAG and LATE_TAG."}],
            "temperature": 0.0,
            "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    aw = rr["choices"][0]["message"]["content"].strip()
    wc = rr["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    assert "TITAN-44219" in aw and "QUARTZ-77301" in aw and wc > 2000, f"Wraparound failed: {aw!r} cached={wc}"
    res["wraparound_snapshot"] = {"prompt_tokens": rr["usage"]["prompt_tokens"], "cached_tokens": wc, "answer": aw}
    print(f"  3. Wraparound snapshot ({rr['usage']['prompt_tokens']} tok, cached={wc}): {aw!r}", flush=True)

    # 4. 42K & 128K needles
    para = "Deterministic distributed state replication requires explicit sequence tracking, bounded ring buffers, and verified memory layouts across compute nodes. "
    for target_k, code in [(42, "EMERALD-61824"), (128, "OBSIDIAN-39405")]:
        n_paras = (target_k * 1024) // 24
        n_idx = int(n_paras * 0.35)
        parts = []
        for idx in range(n_paras):
            if idx == n_idx:
                parts.append(f"\n[VAULT KEY] The authorization passphrase is {code}.\n")
            parts.append(f"Block {idx}: {para}\n")
        t0 = time.perf_counter()
        rn = post_json(
            f"{bf16_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "".join(parts) + "\nWhat is the authorization passphrase in [VAULT KEY]? Reply with only the passphrase."}],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=600.0,
        )
        dt = time.perf_counter() - t0
        an = rn["choices"][0]["message"]["content"].strip()
        pt = rn["usage"]["prompt_tokens"]
        assert code in an, f"Needle {code} missed at {target_k}K: {an!r}"
        res[f"needle_{target_k}k"] = {"prompt_tokens": pt, "elapsed_s": round(dt, 2), "expected": code, "answer": an}
        print(f"  4. Needle {target_k}K ({pt} tok, {dt:.2f}s): {an!r}", flush=True)

    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved MTP parity to {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Model tag, e.g. gemma4_31b_bf16, gemma4_26b_a4b, gemma4_31b_nvfp4")
    ap.add_argument("--mode", choices=["ab", "mtp-parity"], default="ab")
    ap.add_argument("--bf16-url", default="http://127.0.0.1:18000")
    ap.add_argument("--fp8-url", default="http://127.0.0.1:18001")
    ap.add_argument("--max-ctx-k", type=int, default=128)
    args = ap.parse_args()

    if args.mode == "mtp-parity":
        run_mtp_parity(args.bf16_url, RESULTS_DIR / f"flare_{args.tag}_mtp_parity.json")
        return

    sequences = json.loads((CORPUS_DIR / "sequences.json").read_text(encoding="utf-8"))["sequences"]
    bf16_mid = get_model_id(args.bf16_url)
    fp8_mid = get_model_id(args.fp8_url)
    print(f"=== Live Flare A/B [{args.tag}]: BF16={bf16_mid} ({args.bf16_url}) vs FP8={fp8_mid} ({args.fp8_url}) ===", flush=True)

    # 1. Prompt logprobs across all 20 sequences
    print("\n[1/3] Collecting prompt_logprobs (20 sequences, 211,692 scored positions) ...", flush=True)
    bf16_arr = collect_prompt_logprobs(args.bf16_url, bf16_mid, sequences, RAW_DIR / f"flare_{args.tag}_bf16.npz", f"{args.tag}/bf16")
    fp8_arr = collect_prompt_logprobs(args.fp8_url, fp8_mid, sequences, RAW_DIR / f"flare_{args.tag}_fp8.npz", f"{args.tag}/fp8")

    # Compute immediate in-engine BF16-KV vs FP8-KV stats (token-weighted & per-sequence!)
    in_engine_per_seq = {}
    for seq in sequences:
        sid = seq["id"]
        st = compute_top20_kl_pair(bf16_arr[sid], fp8_arr[sid])
        st["category"] = seq["category"]
        st["length"] = seq["length"]
        in_engine_per_seq[sid] = st
        print(
            f"  [in-engine {args.tag}] {sid:22s}: mean_KL={st['mean_kl_top20']:.5f} "
            f"med={st['median_kl_top20']:.5f} p95={st['p95_kl_top20']:.5f} "
            f"top1={st['top1_agree']*100:.2f}% NLL_d={st['nll_delta']:+.4f}",
            flush=True,
        )

    # 2. Decode-path teacher-forced & greedy 128-tok
    print("\n[2/3] Collecting decode-path teacher-forced logprobs & greedy 128-tok outputs ...", flush=True)
    bf16_dec = collect_decode_and_greedy(args.bf16_url, bf16_mid, sequences, f"{args.tag}/bf16")
    fp8_dec = collect_decode_and_greedy(args.fp8_url, fp8_mid, sequences, f"{args.tag}/fp8")

    # 3. Throughput A/B (with #15 wide_paged_decode!)
    print("\n[3/3] Benchmarking prefill & decode throughput ...", flush=True)
    bf16_tp = bench_throughput(args.bf16_url, bf16_mid, sequences, f"{args.tag}/bf16", max_ctx_k=args.max_ctx_k)
    fp8_tp = bench_throughput(args.fp8_url, fp8_mid, sequences, f"{args.tag}/fp8", max_ctx_k=args.max_ctx_k)

    summary = {
        "tag": args.tag,
        "in_engine_bf16_vs_fp8": in_engine_per_seq,
        "bf16": {"decode_greedy": bf16_dec, "throughput": bf16_tp},
        "fp8": {"decode_greedy": fp8_dec, "throughput": fp8_tp},
    }
    out_path = RESULTS_DIR / f"flare_{args.tag}_live.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved live Flare A/B results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
