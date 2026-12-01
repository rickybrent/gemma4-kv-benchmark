#!/usr/bin/env python3
"""HuggingFace BF16 reference evaluation & format-ablation bridge.

Does two jobs for each base model (google/gemma-4-31B-it, google/gemma-4-26B-A4B-it):
  1. Exact HF BF16 scoring of ALL live Flare .npz prompt_logprobs (2K, 8K, 32K) +
     decode-path teacher-forced logprobs + greedy 128-tok outputs (including NVFP4 on 31B!).
     Uses chunked lm_head projection so 32K forward passes never OOM on 96 GiB.
  2. Format-ablation bridge on 2K & 8K sequences (16 sequences = 80,880 scored positions):
     BF16 (ref), FP8 E4M3, Q8_0 (true FP16 block-32 scale, 1.0625 B/elem),
     E4M3 K / BF16 V, BF16 K / E4M3 V, Q8 K / BF16 V, BF16 K / Q8 V — computing ALL THREE KL definitions
     on identical positions: Full-vocab (262K), Top-40 (LocalBench), Top-20 (Flare API),
     plus exact ground-truth NLL / Perplexity delta and Top-1 agreement!
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "corpus"
RESULTS_DIR = ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
WARMUP = 64

SNAPSHOTS = {
    "31b": "/opt/textllm/cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots",
    "26b_a4b": "/opt/textllm/cache/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots",
}


def resolve_snapshot(model_key: str) -> str:
    p = pathlib.Path(SNAPSHOTS[model_key])
    if (p / "config.json").exists():
        return str(p)
    snaps = sorted([d for d in p.iterdir() if d.is_dir() and (d / "config.json").exists()])
    if not snaps:
        raise FileNotFoundError(f"No snapshot found under {p}")
    return str(snaps[-1])


def q_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(x.dtype)


def q_q8_fp16scale(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Block-32 symmetric int8 matching GGML_TYPE_Q8_0 (with true FP16 per-block scale, 34 B / 32 elem)."""
    orig = x.dtype
    xf = x.float()
    n = xf.shape[-1]
    y = xf.reshape(*xf.shape[:-1], n // block, block)
    amax = y.abs().amax(dim=-1, keepdim=True)
    # GGML Q8_0 stores block scale in float16
    scale = (amax / 127.0).clamp_min(1e-7).to(torch.float16).float()
    q = torch.round(y / scale).clamp(-127, 127)
    return (q * scale).reshape(xf.shape).to(orig)


BRIDGE_MODES = {
    "e4m3": (q_e4m3, q_e4m3),
    "q8_0": (q_q8_fp16scale, q_q8_fp16scale),
    "e4m3_k": (q_e4m3, None),
    "e4m3_v": (None, q_e4m3),
    "q8_k": (q_q8_fp16scale, None),
    "q8_v": (None, q_q8_fp16scale),
}


class QuantCache(DynamicCache):
    def __init__(self, key_q=None, value_q=None):
        super().__init__()
        self.key_q = key_q
        self.value_q = value_q

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.key_q is not None:
            key_states = self.key_q(key_states)
        if self.value_q is not None:
            value_states = self.value_q(value_states)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def get_backbone_and_head(model):
    """Return (backbone_fn, lm_head, softcap) supporting Gemma4ForConditionalGeneration & Gemma4ForCausalLM."""
    softcap = getattr(getattr(model.config, "text_config", model.config), "final_logit_softcapping", None)
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        backbone = model.model.language_model
    elif hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        backbone = model.language_model.model
    else:
        backbone = model.model
    lm_head = model.lm_head
    return backbone, lm_head, softcap


@torch.inference_mode()
def run_hidden(model, ids: torch.Tensor, key_q=None, value_q=None) -> torch.Tensor:
    """Run backbone returning last_hidden_state [L, H] in BF16 (avoids 34 GiB 32K full-vocab logits!)."""
    backbone, _, _ = get_backbone_and_head(model)
    cache = QuantCache(key_q, value_q) if (key_q is not None or value_q is not None) else None
    out = backbone(
        input_ids=ids.unsqueeze(0),
        past_key_values=cache,
        use_cache=(cache is not None),
        return_dict=True,
    )
    return out.last_hidden_state[0]


@torch.inference_mode()
def project_logprobs_chunk(lm_head, softcap: float | None, hidden_chunk: torch.Tensor) -> torch.Tensor:
    logits = lm_head(hidden_chunk).float()
    if softcap is not None and softcap > 0:
        logits = torch.tanh(logits / softcap) * softcap
    return F.log_softmax(logits, dim=-1)


def summarize_dist(arr: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }


@torch.inference_mode()
def score_flare_against_hf_hidden(
    lm_head,
    softcap: float | None,
    hidden: torch.Tensor,
    tokens: list[int],
    flare_variants: dict[str, dict[str, np.ndarray]],
    chunk: int = 256,
) -> tuple[dict, dict[str, dict]]:
    """Score multiple Flare .npz variants against exact HF BF16 hidden states in a single chunked lm_head pass."""
    n = len(tokens) - 1  # positions 0..n-1 predict tokens[1..n]
    tgt_ids = torch.tensor(tokens[1:], dtype=torch.long, device=hidden.device)

    hf_tgt_lps = np.empty(n - WARMUP, dtype=np.float64)
    per_var_kls = {v: np.empty(n - WARMUP, dtype=np.float64) for v in flare_variants}
    per_var_top1 = {v: np.empty(n - WARMUP, dtype=np.bool_) for v in flare_variants}
    per_var_tgt_mae = {v: np.empty(n - WARMUP, dtype=np.float64) for v in flare_variants}
    per_var_cand_nll = {v: np.empty(n - WARMUP, dtype=np.float64) for v in flare_variants}
    per_var_missing = {v: 0 for v in flare_variants}

    for begin in range(WARMUP, n, chunk):
        end = min(begin + chunk, n)
        lp = project_logprobs_chunk(lm_head, softcap, hidden[begin:end])  # [C, V]
        top20_lp, top20_id = torch.topk(lp, k=20, dim=-1)
        top20_lp_np = top20_lp.cpu().numpy().astype(np.float64)
        top20_id_np = top20_id.cpu().numpy()
        hf_t = lp[torch.arange(end - begin, device=hidden.device), tgt_ids[begin:end]].cpu().numpy().astype(np.float64)
        out_s = begin - WARMUP
        out_e = end - WARMUP
        hf_tgt_lps[out_s:out_e] = hf_t

        # Renormalized HF top-20 probs
        h_max = np.max(top20_lp_np, axis=-1, keepdims=True)
        p = np.exp(top20_lp_np - h_max)
        p /= np.sum(p, axis=-1, keepdims=True)

        for vname, farr in flare_variants.items():
            f_ids = farr["top_ids"][begin:end]
            f_lps = farr["top_lps"][begin:end].astype(np.float64)
            f_tgt = farr["target_lps"][begin:end].astype(np.float64)

            per_var_top1[vname][out_s:out_e] = (top20_id_np[:, 0] == f_ids[:, 0])
            per_var_tgt_mae[vname][out_s:out_e] = np.abs(hf_t - f_tgt)
            per_var_cand_nll[vname][out_s:out_e] = -f_tgt

            for r in range(end - begin):
                c_map = {int(f_ids[r, j]): float(f_lps[r, j]) for j in range(f_ids.shape[1]) if f_ids[r, j] >= 0}
                floor_lp = min(c_map.values()) if c_map else -30.0
                cl = np.empty(20, dtype=np.float64)
                for j in range(20):
                    tid = int(top20_id_np[r, j])
                    if tid in c_map:
                        cl[j] = c_map[tid]
                    else:
                        per_var_missing[vname] += 1
                        cl[j] = floor_lp
                cl_max = np.max(cl)
                q = np.exp(cl - cl_max)
                q /= np.sum(q)
                per_var_kls[vname][out_s + r] = float(
                    np.sum(p[r] * np.log(np.clip(p[r], 1e-12, 1.0) / np.clip(q, 1e-12, 1.0)))
                )

    hf_nll = float(-np.mean(hf_tgt_lps))
    hf_meta = {"positions": int(n - WARMUP), "hf_nll": hf_nll, "hf_ppl": float(math.exp(min(hf_nll, 20.0)))}
    var_stats = {}
    for vname in flare_variants:
        cnll = float(np.mean(per_var_cand_nll[vname]))
        var_stats[vname] = {
            "positions": int(n - WARMUP),
            "kl_top20": summarize_dist(per_var_kls[vname]),
            "top1_agree": float(np.mean(per_var_top1[vname])),
            "hf_nll": hf_nll,
            "cand_nll": cnll,
            "nll_delta": cnll - hf_nll,
            "ppl_ratio": float(math.exp(min(cnll - hf_nll, 20.0))),
            "tgt_lp_mae": float(np.mean(per_var_tgt_mae[vname])),
            "top20_missing_hits": int(per_var_missing[vname]),
            "_raw_kls": per_var_kls[vname],  # stripped before json dump, used for exact token-weighted quantiles!
        }
    return hf_meta, var_stats


@torch.inference_mode()
def compare_hidden_bridge(
    lm_head,
    softcap: float | None,
    ref_hidden: torch.Tensor,
    cand_hidden: torch.Tensor,
    tokens: list[int],
    chunk: int = 128,
) -> dict:
    """Compute Full-vocab (262K), Top-40 (LocalBench), and Top-20 (Flare API) KL + exact NLL delta simultaneously!"""
    n = len(tokens) - 1
    tgt_ids = torch.tensor(tokens[1:], dtype=torch.long, device=ref_hidden.device)
    kl_full_list, kl_t40_list, kl_t20_list = [], [], []
    top1_hits = 0
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    count = 0

    for begin in range(WARMUP, n, chunk):
        end = min(begin + chunk, n)
        lp_r = project_logprobs_chunk(lm_head, softcap, ref_hidden[begin:end])
        lp_c = project_logprobs_chunk(lm_head, softcap, cand_hidden[begin:end])

        # Full-vocab KL
        p_r = lp_r.exp()
        kl_full = (p_r * (lp_r - lp_c)).sum(dim=-1).clamp_min(0.0)
        kl_full_list.append(kl_full.cpu().numpy().astype(np.float64))

        # Top-40 & Top-20 renormalized KL (exact LocalBench & Flare definitions)
        top40_lp_r, top40_id = torch.topk(lp_r, k=40, dim=-1)
        top40_lp_c = torch.gather(lp_c, dim=-1, index=top40_id)

        for k, dst in ((40, kl_t40_list), (20, kl_t20_list)):
            pr_k = F.softmax(top40_lp_r[:, :k], dim=-1)
            log_pr_k = F.log_softmax(top40_lp_r[:, :k], dim=-1)
            log_pc_k = F.log_softmax(top40_lp_c[:, :k], dim=-1)
            kl_k = (pr_k * (log_pr_k - log_pc_k)).sum(dim=-1).clamp_min(0.0)
            dst.append(kl_k.cpu().numpy().astype(np.float64))

        top1_hits += int((top40_id[:, 0] == lp_c.argmax(dim=-1)).sum().item())
        rows = torch.arange(end - begin, device=ref_hidden.device)
        ref_nll_sum += float(-lp_r[rows, tgt_ids[begin:end]].sum().item())
        cand_nll_sum += float(-lp_c[rows, tgt_ids[begin:end]].sum().item())
        count += end - begin

    kf = np.concatenate(kl_full_list)
    k40 = np.concatenate(kl_t40_list)
    k20 = np.concatenate(kl_t20_list)
    rn = ref_nll_sum / count
    cn = cand_nll_sum / count
    return {
        "positions": count,
        "kl_full": summarize_dist(kf),
        "kl_top40": summarize_dist(k40),
        "kl_top20": summarize_dist(k20),
        "top1_agree": top1_hits / count,
        "ref_nll": rn,
        "cand_nll": cn,
        "nll_delta": cn - rn,
        "ppl_ratio": float(math.exp(min(cn - rn, 20.0))),
        "_raw_full": kf,
        "_raw_top40": k40,
        "_raw_top20": k20,
    }


def load_flare_npz(npz_path: pathlib.Path, seq_ids: list[str]) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(npz_path)
    out = {}
    for sid in seq_ids:
        out[sid] = {
            k: z[f"{sid}__{k}"]
            for k in ("top_ids", "top_lps", "target_ids", "target_lps", "target_ranks")
        }
    return out


def score_decode_and_greedy_vs_hf(model, live_tags: list[str], sequences: list[dict]) -> dict:
    """Compare Flare decode-path teacher-forced logprobs and 128-tok greedy outputs against exact HF BF16."""
    by_id = {s["id"]: s for s in sequences}
    backbone, lm_head, softcap = get_backbone_and_head(model)
    device = next(model.parameters()).device

    # Load live JSONs
    live_data = {}
    for tag in live_tags:
        p = RESULTS_DIR / f"flare_{tag}_live.json"
        if p.exists():
            live_data[tag] = json.loads(p.read_text(encoding="utf-8"))

    if not live_data:
        return {}

    first_live = next(iter(live_data.values()))
    dec_keys = list(first_live["bf16"]["decode_greedy"]["decode_tf"].keys())
    gr_keys = list(first_live["bf16"]["decode_greedy"]["greedy"].keys())

    decode_report = {}
    for dkey in dec_keys:
        sid, pref_s = dkey.rsplit("_at_", 1)
        pref_len = int(pref_s)
        n_steps = len(first_live["bf16"]["decode_greedy"]["decode_tf"][dkey]["gold"])
        toks = by_id[sid]["tokens"][: pref_len + n_steps]
        ids_t = torch.tensor(toks, dtype=torch.long, device=device)
        hid = run_hidden(model, ids_t)
        lp = project_logprobs_chunk(lm_head, softcap, hid[pref_len - 1 : pref_len - 1 + n_steps])
        hf_t20_lp, hf_t20_id = torch.topk(lp, k=20, dim=-1)
        hf_t20_lp_np = hf_t20_lp.cpu().numpy().astype(np.float64)
        hf_t20_id_np = hf_t20_id.cpu().numpy()

        decode_report[dkey] = {}
        for tag, ljson in live_data.items():
            for kv in ("fp8", "bf16"):
                rows = ljson[kv]["decode_greedy"]["decode_tf"][dkey]["rows"]
                kls = []
                t1 = 0
                for i, row in enumerate(rows):
                    if row["chosen_id"] == int(hf_t20_id_np[i, 0]):
                        t1 += 1
                    f_map = {int(k): float(v) for k, v in row["top_logprobs"].items()}
                    floor_lp = min(f_map.values()) if f_map else -30.0
                    h_lp = hf_t20_lp_np[i]
                    p = np.exp(h_lp - np.max(h_lp))
                    p /= np.sum(p)
                    cl = np.array([f_map.get(int(tid), floor_lp) for tid in hf_t20_id_np[i]], dtype=np.float64)
                    q = np.exp(cl - np.max(cl))
                    q /= np.sum(q)
                    kls.append(float(np.sum(p * np.log(np.clip(p, 1e-12, 1.0) / np.clip(q, 1e-12, 1.0)))))
                decode_report[dkey][f"{tag}_{kv}"] = {
                    "positions": len(rows),
                    "top1_match": t1,
                    "top1_agree": t1 / len(rows),
                    "kl_top20": summarize_dist(np.array(kls)),
                }

    greedy_report = {}
    for gkey in gr_keys:
        sid, pref_s = gkey.rsplit("_at_", 1)
        pref_len = int(pref_s)
        toks = by_id[sid]["tokens"][:pref_len]
        inp = torch.tensor([toks], dtype=torch.long, device=device)
        with torch.inference_mode():
            out = model.generate(input_ids=inp, max_new_tokens=128, do_sample=False, use_cache=True)
        hf_gen = out[0, pref_len:].tolist()
        greedy_report[gkey] = {"hf_len": len(hf_gen)}
        for tag, ljson in live_data.items():
            for kv in ("fp8", "bf16"):
                fl_gen = ljson[kv]["decode_greedy"]["greedy"][gkey]["generated_ids"]
                m = min(len(hf_gen), len(fl_gen))
                first_diff = next((i for i in range(m) if hf_gen[i] != fl_gen[i]), m)
                pos_eq = sum(1 for i in range(m) if hf_gen[i] == fl_gen[i])
                greedy_report[gkey][f"{tag}_{kv}"] = {
                    "flare_len": len(fl_gen),
                    "prefix_exact_match": first_diff,
                    "positional_matches": pos_eq,
                    "compared": m,
                }
        print(f"  [greedy vs HF] {gkey}: " + ", ".join(
            f"{k}={v['prefix_exact_match']}/{v['compared']}" for k, v in greedy_report[gkey].items() if isinstance(v, dict)
        ), flush=True)

    return {"decode_tf": decode_report, "greedy": greedy_report}


def aggregate_token_weighted(per_seq: dict, key_fn, raw_key: str) -> dict:
    """Compute exact token-weighted aggregate metrics across all sequences."""
    all_raw = []
    tot_pos = 0
    tot_top1 = 0.0
    tot_ref_nll = 0.0
    tot_cand_nll = 0.0
    for st in per_seq.values():
        pos = st["positions"]
        tot_pos += pos
        tot_top1 += st["top1_agree"] * pos
        tot_ref_nll += st["ref_nll" if "ref_nll" in st else "hf_nll"] * pos
        tot_cand_nll += st["cand_nll"] * pos
        all_raw.append(st[raw_key])
    cat = np.concatenate(all_raw)
    rn = tot_ref_nll / tot_pos
    cn = tot_cand_nll / tot_pos
    return {
        "total_positions": tot_pos,
        "kl": summarize_dist(cat),
        "top1_agree": tot_top1 / tot_pos,
        "ref_nll": rn,
        "cand_nll": cn,
        "nll_delta": cn - rn,
        "ppl_ratio": float(math.exp(min(cn - rn, 20.0))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["31b", "26b_a4b"], required=True)
    ap.add_argument("--flare-tags", nargs="*", default=[], help="Live Flare tags to score against this HF model")
    ap.add_argument("--run-bridge", action="store_true", help="Run 2K/8K format-ablation bridge (FP8/Q8_0/splits)")
    ap.add_argument(
        "--modes",
        nargs="*",
        default=None,
        help="Subset of bridge modes to (re)compute, e.g. --modes q8_v. Existing modes in the output JSON are preserved and merged.",
    )
    args = ap.parse_args()
    if args.modes:
        unknown = [m for m in args.modes if m not in BRIDGE_MODES]
        if unknown:
            ap.error(f"unknown bridge modes: {unknown}; choose from {sorted(BRIDGE_MODES)}")
        bridge_modes = {m: BRIDGE_MODES[m] for m in args.modes}
    else:
        bridge_modes = BRIDGE_MODES

    snap = resolve_snapshot(args.model)
    sequences = json.loads((CORPUS_DIR / "sequences.json").read_text(encoding="utf-8"))["sequences"]
    seq_ids = [s["id"] for s in sequences]

    print(f"Loading HF BF16 model {args.model} from {snap} ...", flush=True)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        snap,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.1f}s", flush=True)
    _, lm_head, softcap = get_backbone_and_head(model)
    device = next(model.parameters()).device

    # Load all requested live Flare .npz files
    flare_variants: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for tag in args.flare_tags:
        for kv in ("fp8", "bf16"):
            p = RAW_DIR / f"flare_{tag}_{kv}.npz"
            if p.exists():
                flare_variants[f"{tag}_{kv}"] = load_flare_npz(p, seq_ids)
                print(f"  Loaded live Flare logprobs: {p.name}", flush=True)

    flare_per_seq: dict[str, dict[str, dict]] = {v: {} for v in flare_variants}
    bridge_per_seq: dict[str, dict[str, dict]] = {m: {} for m in bridge_modes}

    for seq in sequences:
        sid = seq["id"]
        toks = seq["tokens"]
        if not flare_variants and (not args.run_bridge or seq["length"] > 8192):
            continue
        ids_t = torch.tensor(toks, dtype=torch.long, device=device)
        t_s = time.perf_counter()
        ref_hid = run_hidden(model, ids_t)

        # 1. Score all live Flare variants on this sequence (2K, 8K, AND 32K!)
        if flare_variants:
            seq_fvars = {v: d[sid] for v, d in flare_variants.items()}
            hf_meta, vstats = score_flare_against_hf_hidden(lm_head, softcap, ref_hid, toks, seq_fvars)
            for vname, st in vstats.items():
                st["category"] = seq["category"]
                st["length"] = seq["length"]
                flare_per_seq[vname][sid] = st
            line = " | ".join(
                f"{v}: KL={vstats[v]['kl_top20']['mean']:.5f} (med={vstats[v]['kl_top20']['median']:.5f}, t1={vstats[v]['top1_agree']*100:.2f}%)"
                for v in flare_variants
            )
            print(f"  [HF vs Flare {sid:22s}] ({time.perf_counter()-t_s:.1f}s) {line}", flush=True)

        # 2. Format-ablation bridge on 2K and 8K sequences (16 sequences = 80,880 scored positions)
        if args.run_bridge and seq["length"] <= 8192:
            for mode, (kq, vq) in bridge_modes.items():
                cand_hid = run_hidden(model, ids_t, kq, vq)
                bst = compare_hidden_bridge(lm_head, softcap, ref_hid, cand_hid, toks)
                bst["category"] = seq["category"]
                bst["length"] = seq["length"]
                bridge_per_seq[mode][sid] = bst
                del cand_hid
                torch.cuda.empty_cache()
            bline = " | ".join(
                f"{m}: full={bridge_per_seq[m][sid]['kl_full']['mean']:.4f}/t40={bridge_per_seq[m][sid]['kl_top40']['mean']:.4f}/t20={bridge_per_seq[m][sid]['kl_top20']['mean']:.4f}"
                for m in bridge_modes
            )
            print(f"  [Bridge {sid:22s}] {bline}", flush=True)

        del ref_hid
        torch.cuda.empty_cache()

    # Aggregate token-weighted totals and strip raw numpy arrays before JSON serialization
    flare_agg = {}
    flare_clean = {}
    for vname, pseq in flare_per_seq.items():
        if not pseq:
            continue
        flare_agg[vname] = aggregate_token_weighted(pseq, None, "_raw_kls")
        # Also split by context length (2K, 8K, 32K)
        by_len = {}
        for L in (2048, 8192, 32768):
            sub = {k: v for k, v in pseq.items() if v["length"] == L}
            if sub:
                by_len[f"{L // 1024}k"] = aggregate_token_weighted(sub, None, "_raw_kls")
        flare_agg[vname]["by_length"] = by_len
        flare_clean[vname] = {k: {kk: vv for kk, vv in st.items() if not kk.startswith("_")} for k, st in pseq.items()}

    bridge_agg = {}
    bridge_clean = {}
    if args.run_bridge:
        for mode, pseq in bridge_per_seq.items():
            if not pseq:
                continue
            bridge_agg[mode] = {
                "full": aggregate_token_weighted(pseq, None, "_raw_full"),
                "top40": aggregate_token_weighted(pseq, None, "_raw_top40"),
                "top20": aggregate_token_weighted(pseq, None, "_raw_top20"),
            }
            bridge_clean[mode] = {k: {kk: vv for kk, vv in st.items() if not kk.startswith("_")} for k, st in pseq.items()}

    # 3. Decode-path teacher-forced & greedy 128-tok vs HF BF16
    decode_greedy_vs_hf = score_decode_and_greedy_vs_hf(model, args.flare_tags, sequences) if args.flare_tags else {}

    report = {
        "model": args.model,
        "snapshot": snap,
        "flare_vs_hf_aggregate": flare_agg,
        "flare_vs_hf_per_sequence": flare_clean,
        "bridge_aggregate": bridge_agg,
        "bridge_per_sequence": bridge_clean,
        "decode_and_greedy_vs_hf": decode_greedy_vs_hf,
    }
    out_path = RESULTS_DIR / f"hf_eval_{args.model}.json"

    # Merge with any existing report so partial re-runs (e.g. --modes q8_v) never drop
    # previously computed modes or Flare-vs-HF scoring.
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for section in ("bridge_aggregate", "bridge_per_sequence"):
            merged = dict(old.get(section) or {})
            merged.update(report[section])
            report[section] = merged
        if not report["flare_vs_hf_aggregate"]:
            for section in ("flare_vs_hf_aggregate", "flare_vs_hf_per_sequence"):
                report[section] = old.get(section) or {}
        if not report["decode_and_greedy_vs_hf"]:
            report["decode_and_greedy_vs_hf"] = old.get("decode_and_greedy_vs_hf") or {}
        if args.model == "26b_a4b":
            # The 26B file never carries the NVFP4 variants; keep whatever sections were absent.
            for section in ("flare_vs_hf_aggregate", "flare_vs_hf_per_sequence", "decode_and_greedy_vs_hf"):
                if not report[section]:
                    report[section] = old.get(section) or {}

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved HF evaluation & bridge report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
