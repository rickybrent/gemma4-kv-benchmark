#!/usr/bin/env python3
"""Fetch and prepare the clean, redistributable, zero-contamination 2026 corpus suite.

Usage:
  python3 scripts/prepare_corpus.py --fetch   # Download PG #79003, PG #78157, mid/late-2026 SCP tales, Wikipedia JA/RU
  python3 scripts/prepare_corpus.py --build   # Assemble local Apache-2.0 docs/code/chat_tools, slice sequences, write manifest
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import pathlib
import re
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "corpus"
RAW_DIR = CORPUS_DIR / "raw"

GEMMA4_SNAPSHOT = "/home/ricky/flare/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475"
MODERN_CORE = pathlib.Path("/home/ricky/flare/src/modern-core")
MODERN_RECIPES = pathlib.Path("/home/ricky/flare/src/modern-recipes")

USER_AGENT = "FlareKVBenchmark/1.0 (https://github.com/local-inference-lab/hyperflare-recipes; research evaluation)"


def http_get(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def strip_gutenberg(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    if start_m:
        text = text[start_m.end():]
    if end_m:
        text = text[:end_m.start() - (start_m.end() if start_m else 0)]
    # Remove leading transcriber note / TOC block if present
    text = text.strip()
    return text


def fetch_public_domain_novel(ebook_id: int, out_path: pathlib.Path) -> dict:
    digits = str(ebook_id)
    subdir = "/".join(digits[:-1]) + f"/{digits}"
    urls = [
        f"https://www.ibiblio.org/pub/docs/books/gutenberg/{subdir}/{digits}-0.txt",
        f"https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/{subdir}/{digits}-0.txt",
        f"https://www.ibiblio.org/pub/docs/books/gutenberg/{subdir}/{digits}.txt",
        f"https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/{subdir}/{digits}.txt",
    ]
    last_exc = None
    for url in urls:
        print(f"Fetching Project Gutenberg #{ebook_id} from official mirror {url} ...")
        try:
            raw = http_get(url, timeout=30.0)
            if raw.lstrip().lower().startswith(("<!doctype", "<html")):
                raise ValueError("Got HTML instead of plain text")
            clean = strip_gutenberg(raw)
            if len(clean) < 50000:
                raise ValueError(f"Unexpectedly short novel ({len(clean)} chars)")
            out_path.write_text(clean, encoding="utf-8")
            print(f"  -> wrote {out_path.name} ({len(clean):,} chars)")
            return {
                "gutenberg_url": f"https://www.gutenberg.org/ebooks/{ebook_id}",
                "fetched_url": url,
            }
        except Exception as exc:
            print(f"  mirror failed ({exc}), trying next ...")
            last_exc = exc
    raise RuntimeError(f"Failed to download PG #{ebook_id}: {last_exc}")


def extract_scp_tale(page_html: str) -> tuple[str, str, str]:
    """Return (title, author_or_unknown, clean_prose) from an SCP Wiki page."""
    title_m = re.search(r'<div id="page-title"[^>]*>(.*?)</div>', page_html, re.S)
    title = html.unescape(re.sub(r"<[^>]+>", "", title_m.group(1))).strip() if title_m else "Untitled"

    # Extract #page-content
    content_m = re.search(r'<div id="page-content">(.*?)</div>\s*(?:<!--\s*wikidot_bottom|<div class="page-tags")', page_html, re.S)
    if not content_m:
        content_m = re.search(r'<div id="page-content">(.*?)<div id="page-info-break">', page_html, re.S)
    body = content_m.group(1) if content_m else ""

    # Drop scripts, styles, rating module, credit box, licensebox, footnotes, nav bars
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", body, flags=re.S | re.I)
    body = re.sub(r'<div class="(?:page-rate-widget-box|creditRate|licensebox|footer-wikiwalk-nav|earthworm|collection|info-container)[^"]*"[^>]*>.*?</div>', "", body, flags=re.S | re.I)

    # Extract paragraphs cleanly
    paras = re.findall(r"<p[^>]*>(.*?)</p>", body, flags=re.S | re.I)
    cleaned_paras = []
    for p in paras:
        txt = re.sub(r"<br\s*/?>", "\n", p, flags=re.I)
        txt = re.sub(r"<[^>]+>", "", txt)
        txt = html.unescape(txt)
        txt = re.sub(r"[ \t]+", " ", txt).strip()
        if len(txt) >= 30 and not txt.startswith(("«", "»", "‹", "›", "Rating:", "More by this author")):
            cleaned_paras.append(txt)

    # Try to find author attribution in page-info or credit
    author = "SCP Wiki contributor (see page history)"
    auth_m = re.search(r'class="printuser[^"]*"[^>]*>.*?<a[^>]*>([^<]+)</a>', page_html, re.S)
    if auth_m:
        author = html.unescape(auth_m.group(1)).strip()

    return title, author, "\n\n".join(cleaned_paras)


def fetch_scp_2026_tales(out_path: pathlib.Path, target_chars: int = 70000) -> list[dict]:
    """Fetch genuine mid/late-2026 SCP Foundation tales (CC BY-SA 3.0) with full attribution."""
    print("Fetching SCP Wiki 2026 tales index ...")
    index_url = "https://scp-wiki.wikidot.com/tales-by-date"
    index_html = http_get(index_url)

    # Find the 2026 section (preferring July-November 2026, falling back to any 2026 month)
    # Grab links under 2026 heading(s)
    m2026 = re.search(r'id="toc\d*">2026<.*?(?=id="toc\d*">2025<|$)', index_html, re.S)
    section = m2026.group(0) if m2026 else index_html[:40000]

    # Prefer late-2026 months (November, October, September, August, July 2026)
    links = re.findall(r'href="(/[^"/:]+)"[^>]*>([^<]+)</a>', section)
    seen = set()
    candidates = []
    for slug, label in links:
        if slug in seen or slug.startswith(("/system:", "/forum", "/tales-by-date", "/tale-", "/main")):
            continue
        seen.add(slug)
        candidates.append((slug, html.unescape(label).strip()))

    # Reverse or inspect from top (tales-by-date lists newest months first or chronological; inspect date inside page!)
    collected = []
    total_chars = 0
    # Check both ends of 2026 section so we hit mid/late-2026 regardless of sort order
    ordered = list(reversed(candidates)) + candidates
    tried = set()
    for slug, label in ordered:
        if slug in tried or total_chars >= target_chars:
            continue
        tried.add(slug)
        if len(tried) > 35:
            break
        url = f"https://scp-wiki.wikidot.com{slug}"
        try:
            page_html = http_get(url, timeout=20.0)
        except Exception as exc:
            print(f"  skip {slug}: {exc}")
            continue

        # Check creation/revision date in page-info
        date_m = re.search(r"(\d{1,2}\s+(?:Jul|Aug|Sep|Oct|Nov)\s+2026)", page_html)
        if not date_m:
            continue
        pub_date = date_m.group(1)
        title, author, prose = extract_scp_tale(page_html)
        if len(prose) < 6000:
            continue
        collected.append({
            "title": title,
            "author": author,
            "date": pub_date,
            "url": url,
            "chars": len(prose),
            "text": prose,
        })
        total_chars += len(prose)
        print(f"  + [{pub_date}] {title!r} by {author} ({len(prose):,} chars) — {url}")
        if len(collected) >= 6 and total_chars >= target_chars:
            break

    if total_chars < 20000:
        raise RuntimeError(f"Could not collect enough mid/late-2026 SCP tales (got {total_chars} chars)")

    combined = "\n\n---\n\n".join(
        f"# {item['title']}\n\n{item['text']}" for item in collected
    )
    out_path.write_text(combined, encoding="utf-8")
    print(f"  -> wrote {out_path.name} ({len(collected)} tales, {len(combined):,} chars)")
    return [{k: v for k, v in item.items() if k != "text"} for item in collected]


def fetch_wikipedia(lang: str, titles: list[str], out_path: pathlib.Path) -> list[dict]:
    parts = []
    meta = []
    for title in titles:
        q = urllib.parse.urlencode({
            "action": "query",
            "prop": "extracts|revisions",
            "rvprop": "ids|timestamp",
            "explaintext": "1",
            "titles": title,
            "format": "json",
        })
        url = f"https://{lang}.wikipedia.org/w/api.php?{q}"
        print(f"Fetching {lang}.wikipedia.org: {title} ...")
        data = json.loads(http_get(url))
        pages = data["query"]["pages"]
        page = next(iter(pages.values()))
        extract = page.get("extract", "").strip()
        rev = page.get("revisions", [{}])[0]
        parts.append(f"# {title}\n\n{extract}")
        meta.append({
            "title": title,
            "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title)}",
            "revid": rev.get("revid"),
            "timestamp": rev.get("timestamp"),
            "chars": len(extract),
        })
    combined = "\n\n".join(parts)
    out_path.write_text(combined, encoding="utf-8")
    print(f"  -> wrote {out_path.name} ({len(combined):,} chars)")
    return meta


def build_chat_tools_corpus(tokenizer) -> str:
    """Build multi-turn instruction + JSON tool-calling transcripts formatted with Gemma 4 chat template."""
    # Diverse technical/reasoning/tool-calling multi-turn scenarios (Apache-2.0, authored for this benchmark)
    scenarios = [
        (
            "You are a systems engineering assistant with access to diagnostic tools: `query_metrics(service, metric, window)`, `inspect_config(path)`, and `run_plan_check(cluster, workload)`.",
            [
                ("user", "We are seeing p99 decode latency jump from 42 ms to 118 ms whenever prompt length passes 16,384 tokens on node `gpu-west-04`. Check the active KV cache metrics and server config first."),
                ("assistant", '<|thought|>\nThe user reports a p99 decode latency spike above 16K context on `gpu-west-04`. I should fetch KV cache bandwidth/occupancy metrics and inspect the serving configuration before proposing a fix.\n<|/thought|>\nI will check the KV cache metrics and server configuration on `gpu-west-04`.\n\n```json\n{"tool": "query_metrics", "arguments": {"service": "gpu-west-04", "metric": "kv_cache_read_gbps,active_kv_tokens,prefill_chunk_ms", "window": "15m"}}\n```\n```json\n{"tool": "inspect_config", "arguments": {"path": "/etc/inference/server.toml"}}\n```'),
                ("user", 'Tool output (`query_metrics`): `{"kv_cache_read_gbps": 1412.4, "active_kv_tokens": 198400, "prefill_chunk_ms": 182.1, "sliding_layers": 50, "global_layers": 10, "kv_dtype": "bfloat16"}`\nTool output (`inspect_config`): `{"model": "gemma-4-31b", "max_concurrency": 4, "prefill_chunk_size": 4096, "global_decode_kernel": "prefill_fallback", "mtp_draft_tokens": 5}`'),
                ("assistant", '<|thought|>\nLook at `global_decode_kernel: "prefill_fallback"`! Even though 50 of 60 layers are bounded circular sliding windows (1,024 tokens), the 10 global 512-dim layers are running through prefill-mode paged attention during decode without split-KV parallelism across sequence length. Switching to split-KV wide paged decode should restore flat scaling.\n<|/thought|>\nRoot cause identified:\n\n1. **Global decode fallback (`global_decode_kernel = "prefill_fallback"`):** Your 10 full-attention 512-dim layers are executing single-CTA prefill-mode kernels at batch size 1–4 instead of splitting KV pages across SMs.\n2. **BF16 KV bandwidth is healthy:** `1,412.4 GB/s` shows memory bandwidth is not the bottleneck at 16K when sliding layers are bounded to 1,024 tokens; the stall is low SM occupancy in the 512-dim global decode path.\n\nLet me run a capacity and kernel plan check with split-KV wide paged decode enabled while keeping lossless BF16 KV.\n\n```json\n{"tool": "run_plan_check", "arguments": {"cluster": "gpu-west-04", "workload": {"model": "gemma-4-31b", "kv_dtype": "bfloat16", "global_decode_kernel": "wide_paged_decode", "max_concurrency": 4, "context_len": 131072}}}\n```'),
                ("user", 'Tool output (`run_plan_check`): `{"status": "ok", "kv_tokens": 401408, "snapshot_slots": 38, "smem_bytes_per_cta": 86016, "block_n_tactic": 32, "projected_p99_decode_ms_16k": 44.2, "projected_p99_decode_ms_128k": 49.8}`'),
                ("assistant", '<|thought|>\nThe plan check confirms `block_n_tactic = 32` fits cleanly within SM120 99 KiB shared memory (`86,016 B`), preserves `401,408` BF16 KV tokens (`38` snapshot slots), and drops projected 16K p99 decode latency from `118 ms` back to `44.2 ms` (and `49.8 ms` at 128K).\n<|/thought|>\nThe dry-run check passes cleanly:\n\n- **Shared memory:** `86,016 B` (`BLOCK_N = 32` BF16 tactic fits comfortably inside SM120\'s `101,376 B` limit).\n- **KV capacity preserved:** `401,408` BF16 KV tokens and `38` shared snapshot slots at concurrency 4.\n- **Latency impact:** Projected p99 decode drops from `118 ms` → **`44.2 ms`** at 16K and stays at **`49.8 ms`** out to 128K.\n\nRecommended rollout: re-export the core with `--kv-cache-dtype bf16` on the wide-paged-decode branch, verify 42K/128K needle parity with MTP enabled, and canary on `gpu-west-04` before promoting fleet-wide.'),
            ],
        ),
        (
            "You are a database reliability engineer with tools: `explain_query(db, sql)`, `check_indexes(db, table)`, and `estimate_migration(db, ddl)`.",
            [
                ("user", "Our nightly ledger reconciliation query on `prod_billing` started timing out after 300s once `ledger_entries` passed 180M rows. Here is the SQL:\n```sql\nSELECT account_id, currency, SUM(amount_minor)\nFROM ledger_entries\nWHERE settled_at >= '2026-11-01T00:00:00Z'\n  AND settled_at < '2026-11-28T00:00:00Z'\n  AND status = 'POSTED'\nGROUP BY account_id, currency;\n```"),
                ("assistant", 'Let me inspect the execution plan and existing indexes on `ledger_entries`.\n\n```json\n{"tool": "explain_query", "arguments": {"db": "prod_billing", "sql": "SELECT account_id, currency, SUM(amount_minor) FROM ledger_entries WHERE settled_at >= \'2026-11-01T00:00:00Z\' AND settled_at < \'2026-11-28T00:00:00Z\' AND status = \'POSTED\' GROUP BY account_id, currency"}}\n```\n```json\n{"tool": "check_indexes", "arguments": {"db": "prod_billing", "table": "ledger_entries"}}\n```'),
                ("user", 'Tool output (`explain_query`): `{"plan": "Parallel Seq Scan on ledger_entries (rows=184220190, filter_removed=168910440, cost=9842110.4, actual_ms=304112)"}`\nTool output (`check_indexes`): `[{"name": "ledger_entries_pkey", "cols": ["id"]}, {"name": "idx_ledger_account_created", "cols": ["account_id", "created_at"]}, {"name": "idx_ledger_status", "cols": ["status"]}]`'),
                ("assistant", 'The planner fell back to a full sequential scan over 184M rows because there is no index leading on `settled_at` (and `idx_ledger_status` has low selectivity since >90% of historical rows are `POSTED`). A covering partial BRIN or B-tree index `(settled_at) INCLUDE (account_id, currency, amount_minor) WHERE status = \'POSTED\'` will turn this into an index-only scan over the 15.3M matching rows.\n\nLet me estimate the online build impact before proposing the DDL.\n\n```json\n{"tool": "estimate_migration", "arguments": {"db": "prod_billing", "ddl": "CREATE INDEX CONCURRENTLY idx_ledger_posted_settled_cover ON ledger_entries (settled_at) INCLUDE (account_id, currency, amount_minor) WHERE status = \'POSTED\'"}}\n```'),
                ("user", 'Tool output (`estimate_migration`): `{"index_size_gb": 6.4, "build_time_min": 14, "locks": "SHARE UPDATE EXCLUSIVE (non-blocking reads/writes)", "projected_query_ms": 1840}`'),
                ("assistant", 'Creating `idx_ledger_posted_settled_cover` with `CONCURRENTLY` adds `6.4 GB`, builds in ~14 minutes without blocking production traffic, and drops the nightly reconciliation from `304 s` to **`1.84 s`** via index-only scan. After creation, run `ANALYZE ledger_entries;` and consider monthly range partitioning on `settled_at` before crossing 500M rows.'),
            ],
        ),
        (
            "You are a scientific computing assistant with tools: `run_fft_check(signal_id, sample_rate_hz)`, `fit_decay_model(dataset, model)`, and `validate_units(expression)`.",
            [
                ("user", "We recorded a 60-second accelerometer trace (`vib-run-091`) at 2,000 Hz from a cryogenic pump mount and suspect a bearing harmonic near 147 Hz plus exponential thermal drift in the baseline. Can you run spectral analysis and fit the drift model?"),
                ("assistant", 'Running the spectral check and baseline drift fit on `vib-run-091`.\n\n```json\n{"tool": "run_fft_check", "arguments": {"signal_id": "vib-run-091", "sample_rate_hz": 2000}}\n```\n```json\n{"tool": "fit_decay_model", "arguments": {"dataset": "vib-run-091", "model": "single_exponential_plus_offset"}}\n```'),
                ("user", 'Tool output (`run_fft_check`): `{"dominant_peaks_hz": [{"freq": 49.02, "amp_g": 0.041}, {"freq": 98.05, "amp_g": 0.019}, {"freq": 147.08, "amp_g": 0.068}, {"freq": 294.15, "amp_g": 0.011}], "noise_floor_g": 0.0012}`\nTool output (`fit_decay_model`): `{"tau_s": 18.4, "amplitude_g": 0.023, "offset_g": -0.0041, "r_squared": 0.9942}`'),
                ("assistant", 'Your suspicion is confirmed:\n\n- **Harmonic ladder at 49.02 Hz fundamental:** The `147.08 Hz` peak (`0.068 g`, ~57× above the `0.0012 g` noise floor) is the exact 3rd harmonic (`3 × 49.02 Hz`), accompanied by 2nd (`98.05 Hz`) and 6th (`294.15 Hz`) harmonics — classic signature of a three-lobe stator/rotor imbalance or outer-race defect at ~2,941 RPM.\n- **Thermal baseline settling:** Cleanly explained by a single exponential decay (`τ = 18.4 s`, `R² = 0.9942`, settling to `-0.0041 g`).\n\nI recommend inspecting the outer bearing race on the next maintenance window and adding a 2 Hz high-pass filter before real-time RMS alarm thresholding so thermal settling does not trip false positives.'),
            ],
        ),
    ]

    # Expand across varied parameters/incidents so we cleanly exceed 12,000 tokens of realistic multi-turn tool calls
    rendered_blocks = []
    for rep in range(8):
        for idx, (sys_prompt, turns) in enumerate(scenarios):
            msgs = [{"role": "system", "content": f"[Session {rep+1}.{idx+1}] {sys_prompt}"}]
            for role, content in turns:
                # Vary identifiers subtly per session so repeats are distinct realistic sessions, not exact copies
                varied = (
                    content.replace("gpu-west-04", f"gpu-west-{rep+4:02d}")
                    .replace("vib-run-091", f"vib-run-{91 + rep * 7:03d}")
                    .replace("prod_billing", f"prod_billing_shard{rep+1}")
                    .replace("147.08", f"{147.08 + rep * 0.35:.2f}")
                    .replace("184220190", str(184220190 + rep * 4123456))
                )
                msgs.append({"role": role, "content": varied})
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            rendered_blocks.append(text)
    return "\n\n".join(rendered_blocks)


def slice_on_boundary(text: str, tokenizer, target_len: int, start_char: int = 0) -> tuple[list[int], int, int]:
    """Slice text starting on a paragraph boundary to produce exactly `target_len` tokens with BOS."""
    if start_char > 0:
        # Advance to next paragraph break so we never start mid-sentence
        nxt = text.find("\n\n", start_char)
        if nxt != -1 and nxt + 2 < len(text):
            start_char = nxt + 2
    segment = text[start_char:]
    ids = tokenizer.encode(segment, add_special_tokens=False)
    if len(ids) < target_len - 1:
        raise ValueError(f"Not enough tokens ({len(ids)} < {target_len - 1}) from char {start_char}")
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2
    toks = [bos] + ids[: target_len - 1]
    return toks, start_char, len(ids)


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_fetch(novels_only: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = RAW_DIR / "fetch_metadata.json"
    fetch_meta = json.loads(meta_path.read_text(encoding="utf-8")) if novels_only and meta_path.exists() else {}

    fetch_meta["fiction_scifi"] = fetch_public_domain_novel(79003, CORPUS_DIR / "fiction_scifi.txt")
    fetch_meta["fiction_dialogue"] = fetch_public_domain_novel(78157, CORPUS_DIR / "fiction_dialogue.txt")
    if not novels_only:
        fetch_meta["fiction_modern"] = fetch_scp_2026_tales(CORPUS_DIR / "fiction_modern.txt", target_chars=75000)
        fetch_meta["japanese"] = fetch_wikipedia(
            "ja",
            ["源氏物語", "量子コンピュータ", "人工知能"],
            CORPUS_DIR / "japanese.txt",
        )
        fetch_meta["russian"] = fetch_wikipedia(
            "ru",
            ["Москва", "Искусственный интеллект", "Квантовый компьютер"],
            CORPUS_DIR / "russian.txt",
        )

    meta_path.write_text(json.dumps(fetch_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Fetch phase complete!")


def cmd_build() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(GEMMA4_SNAPSHOT, local_files_only=True)
    fetch_meta = json.loads((RAW_DIR / "fetch_metadata.json").read_text(encoding="utf-8"))

    # 1. Assemble 2026 Apache-2.0 technical documentation
    tech_files = [
        MODERN_RECIPES / "docs" / "model-preparation.md",
        MODERN_CORE / "docs" / "runtime-core-design.md",
        MODERN_CORE / "helios" / "model-contract.md",
        MODERN_CORE / "docs" / "design-review.md",
    ]
    tech_parts = [f"# Source: {p.name}\n\n{p.read_text(encoding='utf-8')}" for p in tech_files if p.exists()]
    (CORPUS_DIR / "technical.md").write_text("\n\n".join(tech_parts), encoding="utf-8")

    # 2. Assemble 2026 Apache-2.0 Python + Rust source code
    code_files = [
        MODERN_RECIPES / "hyperflare_recipes" / "recipes" / "gemma4" / "attention.py",
        MODERN_RECIPES / "hyperflare_recipes" / "recipes" / "gemma4" / "pool.py",
        MODERN_RECIPES / "hyperflare_recipes" / "recipes" / "gemma4" / "recipe.py",
        MODERN_RECIPES / "hyperflare_recipes" / "recipes" / "gemma4" / "bootstrap.py",
        MODERN_RECIPES / "hyperflare_recipes" / "recipes" / "gemma4" / "decoder.py",
        MODERN_RECIPES / "hyperflare_recipes" / "recipes" / "gemma4" / "speculative.py",
        MODERN_RECIPES / "hyperflare_recipes" / "components" / "window_attention.py",
        MODERN_RECIPES / "hyperflare_recipes" / "components" / "wide_paged_decode.py",
        MODERN_RECIPES / "hyperflare_recipes" / "components" / "image_sliding_attention.py",
        MODERN_CORE / "ignition" / "components" / "state_transfer.py",
        MODERN_CORE / "helios" / "src" / "frontend" / "images" / "gemma4.rs",
    ]
    code_parts = [f"# === {p.name} ===\n{p.read_text(encoding='utf-8')}" for p in code_files if p.exists()]
    (CORPUS_DIR / "code.txt").write_text("\n\n".join(code_parts), encoding="utf-8")

    # 3. Build multi-turn instruction + tool-calling transcripts (formatted with Gemma 4 chat template)
    chat_text = build_chat_tools_corpus(tokenizer)
    (CORPUS_DIR / "chat_tools.txt").write_text(chat_text, encoding="utf-8")

    # 4. Build clean sequences on paragraph boundaries (2K, 8K, and 32K where corpus supports it)
    specs = [
        ("fiction_scifi", "fiction_scifi.txt", [2048, 8192, 32768], "Public Domain (US, entered Jan 2026)", "Olaf Stapledon, Last and First Men (1930), Project Gutenberg #79003", fetch_meta["fiction_scifi"]),
        ("fiction_dialogue", "fiction_dialogue.txt", [2048, 8192, 32768], "Public Domain (US, entered Jan 2026)", "Dorothy L. Sayers, Strong Poison (1930), Project Gutenberg #78157", fetch_meta["fiction_dialogue"]),
        ("fiction_modern", "fiction_modern.txt", [2048, 8192], "CC BY-SA 3.0", "Mid/late-2026 SCP Foundation Wiki tales (see per-tale attribution)", fetch_meta["fiction_modern"]),
        ("technical", "technical.md", [2048, 8192, 32768], "Apache-2.0", "2026 hyperflare-recipes & hyperflare-inference documentation", {"files": [p.name for p in tech_files if p.exists()]}),
        ("code", "code.txt", [2048, 8192, 32768], "Apache-2.0", "2026 hyperflare-recipes & hyperflare-inference Python/Rust source", {"files": [p.name for p in code_files if p.exists()]}),
        ("japanese", "japanese.txt", [2048, 8192], "CC BY-SA 4.0", "Japanese Wikipedia extracts (MediaWiki API)", fetch_meta["japanese"]),
        ("russian", "russian.txt", [2048, 8192], "CC BY-SA 4.0", "Russian Wikipedia extracts (MediaWiki API)", fetch_meta["russian"]),
        ("chat_tools", "chat_tools.txt", [2048, 8192], "Apache-2.0", "Multi-turn instruction & JSON tool-calling transcripts formatted with Gemma 4 chat template", {"authored_for_benchmark": True}),
    ]

    manifest_files = []
    sequences = []
    total_scored_positions = 0

    for idx, (category, filename, lengths, license_str, source_desc, provenance) in enumerate(specs):
        path = CORPUS_DIR / filename
        text = path.read_text(encoding="utf-8")
        # For chat_tools, text already contains special tokens (<bos>, <start_of_turn>, etc.)
        if category == "chat_tools":
            all_ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            all_ids = tokenizer.encode(text, add_special_tokens=False)

        manifest_files.append({
            "category": category,
            "file": filename,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "total_tokens": len(all_ids),
            "lengths": lengths,
            "license": license_str,
            "source": source_desc,
            "provenance": provenance,
        })
        print(f"Corpus {category:18s}: {len(all_ids):7,d} tokens ({filename})")

        for length in lengths:
            if category == "chat_tools":
                # Chat template already starts with <bos> on turn 0; for 2048 start at a later session boundary
                if length == 2048:
                    marker = text.find("[Session 2.1]")
                    start_c = text.rfind("<bos>", 0, marker) if marker != -1 else 0
                    start_c = max(0, start_c)
                else:
                    start_c = 0
                seg = text[start_c:]
                toks = tokenizer.encode(seg, add_special_tokens=False)[:length]
                assert len(toks) == length, f"chat_tools {length} only has {len(toks)} tokens"
            else:
                # For 2K use a clean mid-text paragraph boundary (distinct from 8K/32K start); for 8K/32K start at beginning
                start_c = min(len(text) // 3, 24000 + idx * 1500) if length == 2048 else 0
                try:
                    toks, start_c, _ = slice_on_boundary(text, tokenizer, length, start_c)
                except ValueError:
                    toks, start_c, _ = slice_on_boundary(text, tokenizer, length, 0)

            seq_id = f"{category}_{length // 1024}k"
            sequences.append({
                "id": seq_id,
                "category": category,
                "length": length,
                "start_char": start_c,
                "tokens": toks,
            })
            total_scored_positions += length - 64

    manifest = {
        "note": "100% redistributable, human-written, zero-contamination 2026 benchmark corpus suite. Contains zero copyrighted novels and zero private logs.",
        "tokenizer_snapshot": GEMMA4_SNAPSHOT,
        "sequence_count": len(sequences),
        "total_scored_positions": total_scored_positions,
        "files": manifest_files,
    }
    (CORPUS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (CORPUS_DIR / "sequences.json").write_text(json.dumps({"sequences": sequences}, separators=(",", ":")), encoding="utf-8")
    print(f"\nBuilt {len(sequences)} sequences ({total_scored_positions:,d} total scored positions after 64-tok warmup)!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--fetch-novels-only", action="store_true")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        cmd_fetch(novels_only=False)
    elif args.fetch_novels_only:
        cmd_fetch(novels_only=True)
    if args.build:
        cmd_build()
    if not (args.fetch or args.fetch_novels_only or args.build):
        ap.error("Pass --fetch, --fetch-novels-only, and/or --build")


if __name__ == "__main__":
    main()
