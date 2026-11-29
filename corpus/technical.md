# Source: model-preparation.md

# Model preparation and serving

## Runtime cores

Run commands from the repository root. Ignition prepares a source checkpoint
into a **runtime core** and publishes a directory entry in
`paths.core_cache` (default `~/.cache/flare/cores`). Its primary,
`model.safetensors`, contains the signed `flare.manifest`, unsigned
`flare.locations`, optional reconstruction hints, and frontend assets. Readably
named safetensors companions hold layer weights, tuning-dependent weights,
initial state, zstd-compressed cubins, and graph records. Cache companions hardlink
immutable payload objects whose identities hash the payload bytes.

The first canonical form packs the core into one `.safetensors` file; the
second is the directory form used by the cache. Export always publishes to that
cache. `ignition convert CACHE_ENTRY --output DIRECTORY` creates a standalone
directory; `ignition convert CACHE_ENTRY --form packed --output FILE` creates
one exact file path. `CACHE_ENTRY` is the path printed by export. Packing and
unpacking preserve signed payloads and require no signing key or GPU. Layer payloads are not grouped by a size threshold. Internal
logical-resource cores use envelope 6 with monolithic, numbered-shard, or
blob layouts. Legacy blob publication uses a fixed maximum of 64 GiB per file;
there is no configurable shard-size threshold.

`ignition export --no-weights` requires the exact stable and tuned weight
payloads in the cache. Initial state and execution resources may change with
the prepared capacities. Preparation and weight reads still occur. Successful
exports select their cache entry as the model's default. Recipes can declare
`export_repository` as the Hugging Face publishing target; prepared storage
uses the shared Flare cache. Multi-host export publishes the complete entry
in the coordinator's cache. See [core snapshots](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#core-snapshots) for cache
management, conversion, and upload.

`ignition export --reuse-weights` uses the model's cached default core as
the weight source. It reuses that version's signed weight hashes and initializer
mappings, skips reading declared numeric weight storage during export, and
hardlinks the cached payloads into the resulting core without rehashing their
contents. Checkpoint loading
and model preparation still run. The checkpoint revision, TP size, architecture,
and declared weight layouts must match; missing or incompatible weights fail
export. Cached weight bytes are authoritative and are not compared with live
tensor values. Use ordinary export after changing weight values or packing.
Reuse includes Engram's file-backed embedding weights and scale planes, in
both shared and row-partitioned table layouts. Their geometry, quantization,
vocabulary map, and hashing parameters must match the cached version.
Graphs and initial state are always exported from the prepared model. See
[export flags](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#31-ignition-command-line-flags) for the metadata requirements.

Each tensor-parallel deployment contains independently prepared rank metadata,
graphs, and kernels. Combining exported deployments can share or reconstruct
byte-identical weights; it cannot create an unexported TP size. Ignition creates
a per-user development signing key when `[publishing]` is absent. `flare run`
needs the corresponding publisher profile and first-use acceptance. See
[signing and development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#signing-and-local-development).
Unsigned rank staging is private to preparation and cannot load in Helios.

Flare loads the core files without Python. Helios is a Rust library;
`flare_heliopause` is a CPython extension imported by Ignition.

Recipes generally use FP8 E4M3 KV storage. Kimi DSpark drafts retain BF16 keys and values,
and Qwen Flash retains BF16 selector keys;
GLM and DeepSeek retain their packed latent formats, including scale metadata and any BF16 rotary fields.
Recurrent state, compressor accumulators, and hidden activations retain their
model-specific precision. Cache writers and attention readers use matching
scales where required, and memory planning includes each cache's declared page
precision and partial-page snapshots.
A core's cache layouts are fixed when it is prepared.

## Environment setup

Set up the preparation environment and build the native CLI:

```sh
uv sync --locked --extra prepare --extra test
cargo build --release --manifest-path flare-cli/Cargo.toml
```

`ignition.runtime_patches` installs process-local fixes for PyTorch 2.14.1+cu132
and Triton 3.8.0. Preparation commands set dependency paths and GPU visibility
before installation. Spawned ranks, tuning replicas, b12x compiler workers, and
Inductor workers install the fixes they require before using the affected code.
Dependency files and shared wheel-cache files remain unchanged. Version and
source-context checks reject incompatible implementations; existing source-patched
installations are also accepted.

The fixes preserve cooperative CUDA launch attributes in serialized kernels,
match Triton's 150-character cache filenames, retain dependencies on mutated
inputs when replacing kernel templates, and reduce compiler bookkeeping costs.
Inductor retains zeroed graph workspaces through the final graph operation, so
its memory planner cannot reuse their storage while the graph still needs it.
Triton's helper cache key uses machine, operating system, and interpreter pointer
width without invoking `file`, avoiding subprocess probing under profiler injection.
Compiled-forward and Torch graph cache identities include the runtime patches.

Standalone Python tools that use Torch or Triton directly must install the fixes
in the same process before compilation or CUDA driver initialization:

```python
from ignition import runtime_patches

runtime_patches.apply()
```

`python scripts/setup_preparation.py` updates FlashInfer to the tip of its `main`
branch, syncs preparation and test dependencies, and rebuilds FlashInfer and
Heliopause. It updates `uv.lock` when the branch advances.

Build dependencies include a C/C++ compiler, CMake, Ninja, pkg-config, Protobuf's
`protoc`, OpenSSL headers, Python headers, and liburing headers. On Ubuntu:

```sh
sudo apt-get install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev
```

Windows native builds also require Perl for the bundled static OpenSSL build,
alongside the C/C++ toolchain. The resulting binaries do not require OpenSSL DLLs.

The JPEG decoder builds its bundled libjpeg-turbo source. Preparation requires
the CUDA toolkit, including `nvcc` and CUPTI. Native build libraries discover
the system toolkit; `[paths] cuda` overrides that discovery with an explicit
toolkit directory.

The `prepare` extra installs `cuda-tile[tileiras]`, including the `tileiras`
compiler toolchain required by cuTile kernels during model preparation.
cuTile discovers its matching compiler tools in the Python environment
independently of the toolkit used for native builds.

The DeepSeek Rust crates share a pinned revision of
[`local-inference-lab/deepseek-recipe`](https://github.com/local-inference-lab/deepseek-recipe)
in `helios/Cargo.toml`. Its `flare` branch exposes normalized-message byte
boundaries, advisory checkpoint hints, and numeric V4.1 reasoning effort.
To update these crates, integrate upstream changes
on that branch, validate the encoder, and update all three dependency revisions
together. Refresh and commit every lockfile that records the crates:
`helios/Cargo.lock`, `flare/Cargo.lock`, `flare-cli/Cargo.lock`,
`heliopause/Cargo.lock`, and `flare-winui/bridge/Cargo.lock`. Run the Helios
frontend/protocol tests and build Flare and Heliopause against the pinned
revision. Compare rendered prompts and token
IDs with upstream when changing encoder behavior.

The preparation dependency tracks the `main` branch of
`local-inference-lab/flashinfer` in `pyproject.toml`; `uv.lock` records the
resolved commit. `.github/workflows/track-flashinfer-main.yml` checks
`local-inference-lab/flashinfer` `main` every 15 minutes and updates `uv.lock`
on `main` when it advances, so `uv sync --locked --extra prepare --extra test`
tracks `main` without manual pin edits. To pull an unmerged commit ahead of the
scheduled refresh, run `uv lock --upgrade-package flashinfer-python` or
`python scripts/setup_preparation.py`.
For local FlashInfer development, install the sibling
checkout explicitly with `uv pip install --python .venv/bin/python --no-deps -e ../flashinfer`;
`uv sync --locked --extra prepare --extra test` restores the Git dependency.
Inspect that checkout and its local changes before modifying it. After changing
Rust code in `heliopause/`, or Helios code used by the extension, rebuild the
installed extension explicitly:

```sh
uv pip install --python .venv/bin/python --no-deps ./heliopause
```

## GPU selection

Inspect GPU occupancy with `nvidia-smi` before preparation or loading. Select
available GPUs explicitly on shared hosts. `--gpus 2` means one rank on GPU 2;
`--gpus 0,1` means two ranks on GPUs 0 and 1. With `CUDA_VISIBLE_DEVICES` set,
indices refer to the exposed device list. Each tensor-parallel size requires a
separately prepared core; a TP2 core cannot be loaded as TP1. Qualified end to
end: Qwen at TP1 and TP2, and GLM at TP4. Not qualified: Qwen at TP4.

## Preparation resources

Core assembly retains file handles and cache leases for every rank's weight
payloads until publication finishes. For sixteen-rank Kimi exports on Linux, set
`ulimit -Sn 65536` in the export shell; its hard limit must allow that value.

Checkpoint reads use b12x's pinned-host reader. Each rank initializes only its
destination GPU for file transfers, avoiding CUDA contexts on its peers' GPUs.

`--autotune-effort off|default|audit` controls b12x candidate filtering.
`off` prepares heuristic choices without tuning races or tuned-selection cache
lookups. `default` races the candidates that pass each kernel family's
performance exclusions. `audit` lifts those exclusions and races every
candidate satisfying correctness, resource, dominance, and explicit
configuration constraints; it exists to check that the default search prunes
no winners and is meant for occasional sampled runs, not routine tuning. The
audit search includes every default candidate. Kernel families retain their
declared tuning axes.

`--lock-gpu-clocks` locks each participating GPU to its maximum supported
graphics frequency for the b12x tuning batch and actual Inductor autotuning
trials during compiled-forward preparation. Frozen warmup, capture, and serving
run without these locks. It applies to serving ranks and
extra tuning replicas, and does nothing with `--autotune-effort off`. The GPU's
UUID selects the device under `CUDA_VISIBLE_DEVICES`. Run with permission to
control clocks: Ignition uses `sudo -n nvidia-smi` when not root. Unsupported
clock control or missing permission fails preparation. Locks reset to driver
defaults after tuning or a Python exception; preexisting manual clock locks
are not restored. Memory clocks and tuning caches are unchanged.

Without extra tuning replicas, tensor-parallel ranks on identical GPUs divide
the candidates of a shared local kernel race and adopt its measured winner.
When the model catalogs differ, preparation groups together each local request,
its dependencies and its declaration aliases. A group can share a race when all
ranks declare the same requests, candidate factories and memory requirements.
The remaining local operations prepare on their owning ranks. Collective kernels
prepare on every participating rank. This applies within one host and across hosts.

Set `[preparation] autotune_effort = "audit"` for a persistent setting; an
explicit flag wins. The plan carries the setting to every preparation rank
and tuning replica. Effort separates cached selections and prepared cores;
identical kernel programs share compilation artifacts across efforts.

Tuning checkpoints each completed measurement batch in a SQLite database beside
the kernel selection cache. Tensor-parallel ranks save independently, including
completed local races waiting for winner exchange. Restarting the same workload
restores measured candidates and the carried winner, then measures unfinished
candidates against that winner. The progress display distinguishes restored,
newly measured, and rejected candidates. An interruption loses the unfinished
measurement batch on each rank; compilation artifacts remain separately cached.

Partial checkpoints require the same candidate program identities, effort,
tuning shard count, and measurement settings. A kernel or predicate change
invalidates the affected race's checkpoint. Completed selection caches remain
usable independently of the tuning shard count. Resource-dependent cooperative
launch rejections are retried after restart; fatal CUDA errors require
restarting preparation in fresh processes.

`--compile-workers N` sets a positive CPU compiler process budget per host for
b12x kernel compilation and complete-forward compilation. Available RAM and
device memory can reduce it; local preparation ranks share the budget. Set
`[preparation] compile_workers = N` for a persistent default; the CLI flag
overrides that setting. Omitting both retains automatic sizing, including
shared-memory limits on DGX Spark.

Forward compilation allocates workers across each host after checking cached
forwards. Ranks without a worker lend missing forwards to other
ranks on that host; every serving rank binds and captures its full catalog.
Concurrency uses a 32 GiB host-RAM estimate per worker, plus device storage on
integrated GPUs. When that estimate admits no worker, one worker per host may
start under the 2 GiB minimum host allowance plus integrated device storage.
These allowances estimate compiler demand; actual peaks depend on the forward.
Linux cgroup-v2 memory limits also constrain the available RAM used for admission.

On integrated GPUs, kernel tuning is divided into memory-bounded jobs. The
terminal dashboard shows the active job number and total job count, with a
separate live display for each job. Redirecting output records plain kernel
progress milestones instead of the terminal dashboard.

`--tuning-gpus LIST` adds local GPU replicas for benchmarking b12x candidates.
The list begins with `--gpus` and continues in complete TP groups: for example,
`--gpus 0 --tuning-gpus 0-3 --compile-workers 24` prepares a TP1 core with
four tuning GPUs. Corresponding GPUs in each replica must match in model and
architecture and have enough free memory for the model and preparation storage.
Helpers exit and release their resources after tuning; serving TP size and capture
devices stay fixed. Serving ranks then compile and capture their forwards.
Both GPU lists use `CUDA_VISIBLE_DEVICES` ordinals. Kernel compilation runs in
CPU workers, independently of the number of tuning GPUs.

`--tuning-gpus` is local-only and cannot be combined with multi-host `--ranks`
preparation, whose ranks divide tuning candidates as described above. An explicit
`--compile-workers` budget applies separately on each host.

Four-row Kimi K3.1 verification on a sixteen-rank decode context group can
select KV records directly on their owning ranks. When FlashInfer provides an
eligible PCIe channel, preparation times this path against the measured global-ID
selection and its physical page mapping. Both use the same rank-major ordering of
FP32 score words and the same causal and page-table checks. Diagnostic calls that
request the global IDs continue to materialize them.

## Exporting runtime cores

Export publishes a directory entry in the shared model cache and prints its
path. In the examples below, replace `CACHE_ENTRY` with that path before running
`ignition convert`. Conversion requires an unused destination and does not append
a suffix. Do not delete an existing core merely to reuse its name. `MODEL` can also be a
supported repository ID or a local source-checkpoint directory. Ignition
downloads missing source weights, loads and tunes kernels, compiles forwards,
warms and captures execution variants, writes the core, and exits.
Compilation is enabled by default; `--no-compile` is for development.
The examples omit default settings. Configuration-file overrides still apply;
inspect `ignition export MODEL --help` and the printed preparation plan for the
resolved capacities. Select idle GPUs explicitly. Native serving listens on
`127.0.0.1:8000` unless configuration or `--host` / `--port` overrides it.
Add `--verbose` for per-phase detail or `--lock-gpu-clocks` to lock clocks during
autotuning.

### Re-exporting with cached weights

After an ordinary export, use `--reuse-weights` when rebuilding graphs with
the same checkpoint, TP size, architecture, and compatible weight layouts.
For a DeepSeek V4.1 TP4 export:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 --reuse-weights
flare-cli/target/release/flare run CACHE_ENTRY --gpus 0,1,2,3
```

Replace `CACHE_ENTRY` with the directory printed by this export. The command
uses the model's cached default version as its weight source and publishes
the resulting core as the default. Checkpoint loading, preparation, and
capture still run; compatible tuning and compilation caches remain reusable.
Use ordinary export after changing weight values or packing, or when no
compatible cached default exists. `--no-weights` instead hashes the live
weights and requires their exact payloads to be cached; it cannot be combined
with `--reuse-weights`.

## Nemotron 3.5 Bolt 74B-A9B 24GB

`nemotron-bolt-24gb` prepares
`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` on one SM120/SM121 GPU.
The recipe includes the C-RADIO encoder for still images. Video is not prepared. LiLiCorr uses the matching
`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr` checkpoint and defaults to
seven draft tokens with adaptive verification. Both checkpoints use the standard
Hugging Face hub cache (`~/.cache/huggingface/hub`), or `[paths].hub_cache` when configured.

This example limits preparation to eight concurrent requests and 64 target rows:

```sh
.venv/bin/ignition export nemotron-bolt-24gb --gpus 0 \
  --max-concurrency 8 --speculative-token-capacity 64
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/nemotron-bolt-images-lilicorr-c8.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/nemotron-bolt-images-lilicorr-c8.safetensors \
  --gpus 0
```

Use `--no-mtp` during preparation to omit the draft model. Mamba-2 prefill
uses b12x's packed selective scan; decode and speculative verification use
FlashInfer state updates. Continuation rows retain BF16 recurrent state,
convolution history, partial FP8 KV pages, and LiLiCorr context and rollback
records. Prefix reuse and speculative acceptance preserve that complete state
through the shared Helios cache contract. Image features enter causal prefill
and may cross chunk boundaries.

Shared experts overlap routing and routed experts for graph capacities through
64 rows. Larger capacities execute those branches serially. LiLiCorr's separately
scaled NVFP4 gate and up projections also overlap. Prepare with
`--no-stream-overlap` to place those projections and expert branches on the main stream.
Routing excludes padded target rows using the packed batch's valid-token count.
The 64-row speculative capacity covers eight requests with seven draft tokens each.
For concurrency 32 with seven draft tokens per request, use
`--speculative-token-capacity 256`.

## Qwen3.8 27B

`qwen3.8-27b` prepares `nvidia/Qwen3.8-27B-NVFP4` for text generation and Qwen
image requests on one GPU.
It uses the canonical Qwen3.5 dense decoder with tensor-scaled FP8 attention
projections and NVFP4 MLP and vocabulary weights. FP8 KV pages and Gated DeltaNet
continuations reside in device memory. The pinned BF16
`incoai/Qwen3.8-27B-DFlash2` draft consumes residual features from target layers
5, 19, 33, 47, and 61 before final normalization, shares the target embedding and
vocabulary head. The prepared noncausal proposal block contains the pending token
and the configured maximum draft count, supporting one through sixteen positions;
the checkpoint retains its declared eight-token block metadata. Speculation defaults
to seven draft tokens with adaptive packed verification capped at 128 physical
target rows and a 64-graph budget. Accepted GDN corrections commit into one
recurrent row per request. Five 2,048-token FP8 draft KV rings per continuation
track target consumption without lag and survive prefix snapshot/restore.
The recipe has no host-mapped tables.

Image preparation loads the snapshot's `model.visual.*` BF16 vision tower and
captures Qwen image graphs for 256, 1,024, 4,096, and 16,384 patches. Each
captured vision graph validates and sanitizes its patch window, encodes it, and
publishes image features into the shared `VisionState` feature arena through
`PreparedFeaturePublication`. Prefill replaces the embeddings at image-token
positions (token 248056) with the published rows. Each feature slot holds
16,384 BF16 vectors of width 5,120 (167,772,160 bytes, or 160 MiB).
`--image-concurrency` defaults to the smaller of four and `--max-concurrency`
and is configured on the command line. Fixed persistent vision storage declares
1,023,172,092 bytes (the 921,460,192-byte BF16 vision tower plus 101,711,900
bytes of float32 patch upload and handoff metadata), and each feature slot adds
167,772,160 bytes (1,694,260,732 bytes declared for four slots). Vision scratch
is released before graph capture; on DGX Spark GB10 (SM121) at concurrency 4,
a four-slot DFlash2 image export retains 25.15 GiB (27,000,832,000 bytes, 103
graphs) of fixed device storage versus 23.56 GiB (25,302,138,880 bytes, 99
graphs) for `--language-model-only` (+1,620.00 MiB).

`--language-model-only` omits the vision tower, image graphs, and vision
storage, producing the text-only catalog: no image frontend or three-axis prompt
positions are declared, the continuation row is 158,148,864 bytes (193,865,984
with DFlash2), and the tuning identity names `qwen38-dense.graph-inputs.v1`. An
image-enabled preparation stores a 256-byte larger row (158,149,120 bytes, or
193,866,240 with DFlash2) for the per-request rotary offset and names
`qwen38-dense.graph-inputs.v2` with the slot count and patch capacities. Because
default `qwen3.8-27b` and `qwen3.8-27b-qad` plans reserve image storage (for
four image slots on one 32 GiB SM120 GPU at four requests, fixed storage rises
from 27.64 GiB to 29.22 GiB), the planner refuses the default four-slot DFlash2
image plan with 31 GiB free on an RTX 5090. Use `--image-concurrency 1` for the
qualified profile below. `--language-model-only` retains the 27.64 GiB
text-only footprint, and lower `--max-concurrency` or `--no-mtp` can reduce
the memory requirement.
Combining `--language-model-only` with `--image-concurrency`, requesting image
preparation against a snapshot without `model.visual.*` weights, or requesting
image slots in `qwen3.8-27b` `ignition bench` is a usage error.

The decoder reads three-axis prompt positions from the frontend contract and
assigns the checkpoint's 11/11/10 interleaved sections to its 32 rotary
frequency pairs. A text-only preparation declares no prompt positions and rotates
every token at its own index. When a preparation declares three-axis positions,
each continuation row stores the offset between a request's rotary position and
its token index; decode, the DFlash2 draft, and snapshot/restore reuse that
offset, while KV page addressing keeps the token index.

Image export and serving with declared storage are qualified for `qwen3.8-27b`
on DGX Spark GB10 (SM121), including single-image, multi-image, and
restored-prefix image requests with DFlash2 enabled and disabled, and published
feature and prompt/decode logit comparison against the BF16-dequantized
Transformers reference.

On a 32 GiB RTX 5090 (SM120), the dense vision tower uses the Transformers
patch convolution and Torch variable-length FlashAttention. The compiled
configuration uses four request slots, one vision slot, a 2,048-token prefill
chunk, and DFlash2. Its core declares 95 graphs and 24.41 GiB of fixed device
mappings. Native serving is validated with a four-image prompt, image prefix
restoration, and four overlapping requests with one image request and three
text requests. Vision replay is checked against Transformers on the RTX 5090
at all four patch capacities. The image prompt feature and logit test
compares the RTX 5090 prepared path with the BF16 Transformers forward on GB10.
`docs/TODO.txt` tracks QAD image qualification and biased BF16 vision
projections on SM103.

```sh
.venv/bin/ignition export qwen3.8-27b --gpus 0 --max-concurrency 4 \
  --image-concurrency 1 --prefill-chunk-size 2048 --autotune-effort off
```

Prepare on the same GPU architecture as the serving device:

```sh
.venv/bin/ignition export qwen3.8-27b --gpus 0
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/qwen38-27b-tp1.safetensors
```

`qwen3.8-27b-qad` selects the pinned
`local-inference-lab/Qwen3.8-27B-NVFP4-QAD` checkpoint. Its calibrated NVFP4 MLPs,
MXFP8 GDN projections, BF16 full-attention and vocabulary weights, and trained
FP32 normalization weights retain their stored precision by default.
`--online-mxfp8` converts eligible BF16 target attention/MLP projections and
DFlash2 context, attention, and MLP projections to MXFP8 while loading. Existing
packed weights, normalization, grouped-convolution parameters, and candidate
selector weights are unchanged. With a BF16 checkpoint vocabulary head,
`--draft-head-quantization nvfp4` or `mxfp8` creates a separate proposal head;
the target vocabulary head retains BF16 precision. For example:

```sh
.venv/bin/ignition bench qwen3.8-27b-qad --online-mxfp8 --draft-head-quantization nvfp4 --gpus 0
```

Use `--mtp-draft-tokens N` to select zero through fifteen prepared draft tokens.
Width-one rounds retain draft context so adaptive verification can resume wider
rounds. The proposal block, GDN correction records, and convolution rollback
storage derive from the configured maximum verification width. Packed target
capacity remains independent of the logical request-by-width sampling capacity.
Planning reserves 193,866,240 continuation bytes per row for image-enabled
preparations (193,865,984 with `--language-model-only`), the supported
sixteen-position maximum; narrower preparations allocate their exact smaller
continuation layout.

For eight concurrent text-only requests on `qwen3.8-27b-qad` with fifteen drafts
and a 64-token packed target budget (omit `--language-model-only` only when
testing unqualified QAD image preparation):

```sh
.venv/bin/ignition export qwen3.8-27b-qad --gpus 0 --language-model-only \
  --max-concurrency 8 --prefill-chunk-size 4096 --mtp-draft-tokens 15 \
  --speculative-token-capacity 64 --speculative-graph-budget 64 \
  --online-mxfp8 --draft-head-quantization mxfp8
```

The recipe context capacity is 262144 tokens.
`--no-mtp` skips the draft download and omits its weights and state during preparation;
`flare run CORE --mtp-draft-tokens 0` selects the core's ordinary graphs.

For complete GPU graph round latency without core export, use:

```sh
.venv/bin/ignition bench qwen3.8-27b --gpus 0 --output /tmp/qwen38-rounds.json
```

This prepares only the selected benchmark graph catalog. Defaults cover request
batches 1, 2, and 4, verification width eight, and consumed contexts 512, 2,048,
8,192, and 16,384 tokens. Timing uses real prefilled contexts and restores full
cache and speculative state before each sample, outside CUDA event timing.
The [benchmark CLI](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#gpu-graph-latency-benchmark) defines workload
selection, repetitions, seeds, and the equal-weight latency score. Native
serving measurements use an exported core with `flare run`.

To time a complete Inductor-compiled prefill graph at one exact chunk size:

```sh
.venv/bin/ignition bench qwen3.8-27b --gpus 0 --prefill \
  --prefill-chunk-size 4096 --contexts 0 --output /tmp/qwen38-prefill.json
```

`--contexts` specifies consumed tokens preceding the timed chunk. Admission,
prefix preparation, and state restoration remain outside timing. DFlash2
context assimilation is included by default; add `--no-mtp` for target-only
prefill. This mode prepares no decode or speculative round graphs.

## Qwen3.8 Flash

Enable hybrid history drafting at serving startup with
`flare run CORE --history-drafts`; disable it with `--no-history-drafts`.
These options use the core's existing MTP graphs and are not export settings.

Export Qwen with up to five MTP draft tokens per round:

```sh
.venv/bin/ignition export qwen3.8-flash --gpus 2
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/qwen38-tp1-mtp5.safetensors

.venv/bin/ignition export qwen3.8-flash --gpus 0,1
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/qwen38-tp2-mtp5.safetensors
```

Qwen defaults to 32 concurrent requests, five MTP draft tokens, and 128 target-token
rows, with explicit flags and configuration taking precedence. Verification is
rectangular: the default catalog covers five drafts per request through batch 16
and three drafts at batch 32. A core's capacities are fixed at export.

`ignition export qwen3.8-flash --speculative-method dflash2` selects
[`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
at revision `a22a1744e85c17364dcc54a6a420af7135d4c7f6` instead of the checkpoint's
MTP module. Draft proposals use an eight-token block and up to seven verified
drafts; the default is five drafts and 128 target-token rows. The target
captures completed zero-based layers 5, 15, 25, 35, and 45 after averaging its four
hyperconnection streams. Five independent draft attention layers retain the last
2,048 accepted target positions. These rings are included in continuation
snapshots and restored with the target's GDN, QSA, PLE, and position state.
Mixed prefill is rejected; separate prefill and verification graphs retain the
same target arithmetic. `--online-mxfp8` converts the draft's eligible BF16
projections, and `--draft-head-quantization nvfp4` or `mxfp8` prepares a separate
proposal vocabulary head. Target weights retain checkpoint precision.

`ignition export qwen3.8-flash --force-moe-decode-a16` prepares the NVFP4 target
routed experts as one packed W4A16 weight owner. Decode and speculative
verification use A16 at every row count; separate prefill graphs use calibrated
A4 from the checkpoint activation scales. The option requires SM120/121 and
rank-local intermediate width divisible by 64 (TP1/2); mixed prefill is rejected
because its prompt and decode rows share one expert call. Shared experts and MTP
retain their declared precision. Preparation records the resolved option in the
plan and `PreparationManifest`; compatible weight reuse requires the packed
layouts and activation scales prepared for that option.

`ignition export qwen3.8-flash --gpus 0,1 --shard-hyperconnections` partitions
the 320-wide hyperconnection bottleneck across ranks, including target and MTP
final mixers. Each rank loads its down-projection rows and up-projection columns;
normalization and residual injection stay replicated. Partial gate logits round
to BF16 before transport, and the reduced BF16 logits feed sigmoid and the stream
mean. This changes reduction rounding relative to the replicated projection.
The option requires TP2 or TP4 and is recorded in the core's rebuild metadata.
Replicated execution is the default: the compute savings must outweigh the extra
10,240-element reduction per mixer and token. Changing the option requires a
fresh export; `--reuse-weights` requires matching prepared weight layouts.

Vision recipes accept `--image-concurrency N` on the command line, independently
of `--max-concurrency`, defaulting to `min(4, max_concurrency)`. Text-only
recipes do not accept `--image-concurrency`.
Helios reserves a feature slot when a request needs vision computation. Requests
whose image spans are already covered by a reused prefix checkpoint need no
feature slot. Requests needing a slot queue when those slots are occupied;
eligible requests continue to admit. A reserved slot remains owned until
request retirement, including completion of outstanding GPU work after cancellation.
The limit does not change images per request or the prepared patch capacities.
Changing it requires exporting the core again.
Cores with vision require the prepared feature-slot capacity and binding.
Images replay one at a time into bounded windows in the request's feature buffer.
Chunked prefill consumes each window before the buffer is reused. Combined image
tokens may exceed the buffer's capacity; each image must fit one window and a
captured patch capacity. HTTP body and total context limits also apply.
PNG, JPEG, static WebP, and non-animated GIF data URLs are accepted.

For Qwen3.8 Flash, each feature slot holds 16,384 BF16 vectors of width 2,560: 80 MiB per
rank. Four image slots therefore reserve 320 MiB even with 32 active request slots.

N-gram tables use indirect delivery exclusively: every graph consumes compact
GPU row buffers filled by Helios. Qwen PLE tables are stored once in the core.
Helios reads the 26.8 GiB table from disk by default, sharing the reader and
row cache across local GPUs;
`flare run --embedding-table-storage ram` keeps it in resident host memory.
The graph publishes GPU-produced lookup IDs before layer
0 and waits for row delivery at the layer-1 consumer. Disk and RAM delivery
use the same prepared model graphs; the flag selects table storage only.

## GLM 5.3 Flash

The GLM recipe supports one, two, or four GPUs, including TP1 on DGX Station.
Its logical context is 1,048,576 tokens; the default 4096-token prefill chunk
controls graph execution size independently of that context. The
`glm-5.3-flash` alias selects `nvidia/GLM-5.3-Flash-FP4-Local`.

`glm-5.3-flash-nvfp4` selects
`local-inference-lab/GLM-5.3-Flash-NVFP4@378ca54585c46542bad1f3cb3ed0d73ae51cdb62`.
It retains BF16 text and vision projections, calibrated NVFP4 target experts,
and MXFP8 draft experts. Target sampling retains the BF16 vocabulary head. The
draft layer proposes with an NVFP4 copy of that head, quantized at load;
verification uses the BF16 head.

This checkpoint is qualified on four SM120 GPUs at TP4 only: it exports with
every warmup and capture and serves, and its first-token log probabilities on
token-ID prompts differ from vLLM's by no more than two vLLM runs differ from
each other. GIF and JPEG image answers are less reliable than vLLM's. TP1, TP2,
SM103 and SM121 are not qualified; `docs/TODO.txt` lists the open checks. Its
MXFP8 draft experts require SM120 or
SM121. On SM103, preparation refuses them before any rank starts unless
speculation is disabled with `--no-mtp`. Its indexed weights total
198,042,331,512 bytes; split evenly across two GPUs they occupy 99,021,165,756
bytes (92.2 GiB) each, before replicated tensors and runtime allocations.

Routed-expert activation precision differs between the two checkpoints. On SM120
and SM121 the calibrated checkpoint's target experts, declared plain NVFP4, run
NVFP4 activations (A4) at every batch size, and its MXFP8 draft experts run
MXFP8 activations (A8). The NVIDIA checkpoint's target experts, declared with
compressed block scales, run 16-bit activations (A16) for decode with A4 launches
for prefill, and its draft experts run A16. A comparison between the two
checkpoints, or against another runtime, accounts for this difference. The
chat template's default reasoning effort is max, so a runtime that defaults to
another effort renders different prompts unless the request names the effort.

The NVIDIA alias annotates matching bundled template bytes locally. The
calibrated checkpoint's pinned bundled digest selects the canonical inference
template from `zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c`,
downloaded through the configured hub cache once, before any rank starts, so a
failed download is reported from the command line at every rank count. The
model author's template defines the prompts, and the canonical copy differs
from the checkpoint's bundled copy in one rendered way: a message with null
content, such as an assistant message that only calls tools, renders no text,
where the bundled copy writes the word `None` into the history. Tool results
render identically (the bundled copy matches them by scanning, the canonical
one by sorting). Unknown bundled bytes
are rejected with their digest. The template is not part of the checkpoint
snapshot, so downloading the checkpoint does not fetch it. An offline host needs
that revision in its hub cache before export. On a connected host, run

```sh
hf download zai-org/GLM-5.3-Flash chat_template.jinja \
    --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c --cache-dir <hub cache>
```

and copy the resulting cache entries to the offline host's hub cache.

Projection formats follow each checkpoint's ModelOpt declarations. The NVIDIA
checkpoint uses MXFP8 for KDA Q/K/V, dense MLPs, and the vocabulary head;
block-FP8 with FP32 scales for MLA projections and shared experts; and BF16 for
recurrent gates, indexer projections, and MLA key/value absorption. Compatible
projections are fused within each precision group. Normalization retains BF16
or FP32 checkpoint weights. On the NVIDIA checkpoint, learned drafts use the
target MXFP8 vocabulary head.

Image preparation includes the checkpoint's replicated vision tower and native
image processor. The tower merges four patches into each image feature, with
captured capacities from 64 through 32,768 patches. Each feature slot holds an
8192-feature window; the shared scheduler reuses that window as image prompts
advance. `--image-concurrency` defaults to the smaller of four and text
concurrency. `--language-model-only` omits image weights and graphs.

### Prefill context transport

Context-parallel prefill builds each layer's global latent slab from every rank's
cache with one of two transports. Peer pull reads the peers' caches directly. The
ring packs each rank's latent records, gathers them in windows of 65,536 records
per rank through b12x's neighbor-only ring byte gather (a kernel run by eight CTAs
through the channel's peer-accessible staging banks, not a copy engine), and
scatters them into the slab. Peer pull is the default.

With one host, four ranks on SM120 GPUs, compiled forwards, and
`--autotune-effort default` or `audit`, the
"Tune prefill context transport" phase races the two transports. It runs after
child kernel tuning and before model-forward compilation and capture, and binds the
winner to every prefill gather. Both transports must reproduce exact latent bytes
and slab padding, and the winner must also reproduce them at a length the race never
times. The race scores each transport by its mean latency over gathers at 5
positions, 8,191 positions, and the full slab, so the longest context dominates the
choice. Every rank must select the same transport, or preparation fails. The
selected implementation and the race's record are reported under
`context_compositions` in preparation measurements.

Control. `--autotune-effort off`, eager forwards
(`--no-compile`), and `--no-context-parallel` prepare without the race and keep peer
pull. Other GPU architectures, other rank counts, and TP1 never run it, and
cross-host preparation keeps its RoCE gather. If the race fails, preparation stops
with its error; use one of the options above to prepare without it.

Costs. The race compiles and captures one trial forward per transport on every
preparation, as the Kimi candidate-selection race does; a cached selection skips
only the timing. The ring's staging and kernel plans exist whenever the race runs,
even if pull wins. When the ring is selected, each prefill forward allocates a
record window in its graph pool: 65,536 records of 528 bytes for each of the
context-parallel ranks, 132 MiB at four ranks. The ring runs
every window of the prepared slab whatever the context length, so its latency has a
floor proportional to the window count, one per 65,536 records per rank; for short
contexts peer pull is faster, and peer pull's latency grows with the context. The
private trial holds a full slab, the peer cache and a record window per GPU, in
addition to the model's memory, and is released before KV sizing.

Qualification. Qualified: TP4 on one host with four RTX PRO 6000 Blackwell GPUs
(SM120, PCIe Gen4 x16) in which `nvidia-smi topo -m` reports every GPU pair as NODE
(PCIe through host bridges, one NUMA node). There the race selects the ring, and a
TP4 core of `nvidia/GLM-5.3-Flash-FP4-Local` prepared with FlashInfer 598c8547
serves prompts of 258,000 tokens with the ring. Not qualified: TP2, GPUs
behind PCIe switches or in host-bridge arrangements other than this host's, SM121,
and loading cores prepared before the race existed.

Selection cache keys cover geometry and executable identities, as for every
collective race; they do not cover PCIe wiring. Both transports reproduce the same
bytes, so a winner cached under different wiring costs speed only, not
correctness. To race again after changing a host's wiring, delete the `preparation`
directory under `<kernel_cache>/b12x` (by default `~/.cache/flare/kernels/b12x/preparation`).
That discards every cached tuning selection kept there, and the next export tunes
again.

## DeepSeek V4.1 Flash

The `deepseek-v4.1-flash` alias selects `deepseek-ai/DeepSeek-V4.1-Flash-1017`
and supports TP3 and TP4 text generation, reasoning, DSML tool calls, and images
when the checkpoint contains its vision encoder.
TP3 partitions the 2304-wide routed and shared experts into 768-wide shards
without padding. Attention partitions whole output groups: padding eight groups
to nine gives each rank three groups and 24 heads. The last rank's extra group
has zero query and output weights; all checkpoint weights and scales remain
unchanged. Vocabulary shards contain 43136 rows each; the 128 extra gathered
logits are excluded before sampling. Engram's projection input columns divide its 24 heads evenly across three
ranks. Every host stores full Engram tables in checkpoint row order; local ranks
share table reads and bounded host caching. Graphs request canonical table rows,
and each rank selects its head columns for the partial projection before reduction.
Exports use the native DeepSeek V4.1 prompt encoder and include only the tokenizer
asset. Vision exports bind the atomic `<｜deepseek_image｜>` token as ID 129264,
which must agree with checkpoint `image_token_id`. Cores without explicit
prompt-encoder metadata use their tokenizer and Jinja template.
Sampling defaults are temperature 1.0 and top-p 1.0, following the
[model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference).
Target vocabulary projections keep the checkpoint's BF16 weights and produce
FP32 logits for generation, prompt scoring, and cached-prefix resume. Proposal
head precision is configured separately with `--draft-head-quantization`.
Preparation losslessly compresses backbone and DSpark MXFP4 expert scales with
CSF by default. Compressed scales stay resident, with shared
expansion buffers reused by serial expert layers. Planning conservatively estimates
3% less resident weight storage; loading measures the actual allocation.
`--expert-scale-compression native` preserves native scales. MLA arithmetic defaults
to BF16; `--mla-compute-mode auto` lets b12x select arithmetic while preserving
packed KV storage.
DSpark is its learned draft method. Preparation defaults to seven draft tokens,
32 concurrent requests, a 4096-token prefill chunk, a 128-row physical target
capacity, and a budget of 64 packed round graphs. Positive-depth DSpark uses
packed GPU prefix selection automatically.
Each captured round contains proposal generation, GPU prefix allocation, target
verification, and accepted-state commit. Width-one graphs retain draft context
without generating proposals. Ordinary graphs remain available for native
`--mtp-draft-tokens 0`; `--no-mtp` omits draft weights during preparation.
Standalone proposal, verification, and joined wider speculative graphs are not
registered in the packed catalog. Image preprocessing preserves the checkpoint's
row-major patch layout and 1024-token image limit.

`--speculative-token-capacity` bounds physical target rows;
`--speculative-graph-budget` independently controls the number of packed rounds.
For each power-of-two request bucket `B`, the catalog retains capacities
`B + 1` and `min(token_capacity, B * (draft_tokens + 1))` when that interval is
nonempty. These endpoints preserve the smallest positive aggregate draft budget
and full-width verification wherever it fits. Width-one continuations cover
every request bucket independently and do not consume the packed graph budget.

Additional graphs refine the largest ratio between adjacent capacities across
all buckets. Each refinement inserts the integer nearest the geometric midpoint
that minimizes the larger resulting ratio. Equal ratios prefer smaller batches,
then smaller capacities. Comparing ratios gives each batch the same relative
resolution rather than assigning all graphs to the largest absolute row range.
At a fixed row cap, increasing the graph budget adds one distinct graph at a
time and preserves every graph already selected. Integer row capacities limit
the available resolution: larger budgets saturate at every valid capacity.
Budgets below the endpoint count fail before preparation; the default request
and token capacities require at least 12 packed graphs.

With seven drafts, 128 target rows, and a 64-graph budget, the catalog contains:

| Captured request capacity | Packed graphs | Minimum / maximum target rows |
|---|---:|---:|
| 1 | 7 | 2 / 8 |
| 2 | 10 | 3 / 16 |
| 4 | 12 | 5 / 32 |
| 8 | 12 | 9 / 64 |
| 16 | 14 | 17 / 128 |
| 32 | 9 | 33 / 128 |

These 64 combined packed rounds and six width-one continuations are separate
from ordinary decode, prefill, maintenance, and vision graphs. The persistent
preparation catalog prints every selected capacity. At batch 32, the 128-row
cap permits four target rows per request on average, while proposal generation
still produces seven drafts per request. Raising the row cap permits longer
aggregate verification prefixes; raising the graph budget improves resolution
within that cap and increases capture and retained graph resources.

The host owns admission, cohort membership, and cache reservations. The captured
round assigns prefixes from native proposal confidence and reports one terminal
completion. Native scheduling compares complete measured round cost and expected
emitted-token value across the packed and width-one candidates. Prefix limits
include output and context budgets, grammar constraints, and host-stop barriers.
Physical target padding executes at the captured row capacity.
Its 188.8 GiB of Engram tables are stored once in the core in checkpoint
row order. Every host needs the complete tables; local ranks share their
reader and host cache. Projection input columns are assigned round-robin by
hash head, so each TP4 rank computes two bigram, two trigram, and two four-gram
head contributions and reduces its partial projection before residual mixing.
Table rows and projection scales retain checkpoint precision.
Disk storage reads rows on demand through bounded direct-I/O staging;
`flare run --embedding-table-storage ram` loads the complete tables into
ordinary resident memory. Both modes copy compact rows into each rank's prepared
buffers and signal captured consumer events. Preparation appends the immutable
checkpoint spans without materializing the tables.
For disk storage, `--embedding-table-resident-scales` retains the original scale
bytes in RAM and removes scale reads on row-cache misses. This is enabled by
default on discrete GPUs and disabled when any selected GPU shares host memory.
Use `--no-embedding-table-resident-scales` to disable it explicitly. The scale
planes are shared across local ranks and add to the host's row-cache budget.
The loader reserves this memory before sizing KV storage.
Export with the recipe defaults on four available GPUs, then optionally create
a standalone packed file and serve it:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/deepseek41-tp4.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/deepseek41-tp4.safetensors \
  --gpus 0,1,2,3
```

For four DGX Sparks with one GPU per host, replace `--gpus 0,1,2,3` during
export with `--gpus 0 --ranks 4 --rendezvous 10.200.0.12:29630` and start an
`ignition join` process on each peer. Rank zero retains the checkpoint; peers
request their weight ranges during preparation. From a paired controller, use
`flare orbit run maxwell:/data/flare-runtime/deepseek41-tp4.safetensors --cluster sparks --gpus 0`
with a four-node `sparks` cluster. The prepared model uses RoCEnante collectives
across hosts. See [multi-host preparation and serving](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for
preparation authentication, orbit setup, and rank placement.

For three Sparks, use `--ranks 3` and join peer ranks 1 and 2. Launch the TP3
core with `flare orbit run NODE:CORE --nodes NODE,PEER1,PEER2 --gpus 0`,
listing hosts in preparation rank order.

On GB10, a TP3 core with 32 concurrent requests, four image slots, seven
DSpark drafts, BF16 MLA, and CSF expert scales occupies about 104.7 GiB per
rank before physical cache backing. Use `--memory-limit=-1G` when launching
this configuration to retain a 1 GiB reserve. The integrated-memory planner
also preserves its separate 5% system allowance and 2 GiB host allowance.
A 4 GiB reserve leaves insufficient memory for continuation rows. Disk-backed
Engram tables retain the default 1 GiB row cache per host.

`--image-concurrency` defaults to the smaller of four and `--max-concurrency`.
For example, add `--max-concurrency 64` during export to
prepare 64 text request slots while retaining four independent image feature slots.
The native server can lower text concurrency at load time. Engram histories
exclude image positions, so n-grams cannot cross an image boundary.

DeepSeek V4.1's logical cache pages cover 128 tokens across compressed latent and
index regions with different byte sizes. Continuation rows retain sliding
windows, pending compression state, partial pages, DSpark context windows, and the
last hidden state. Both use runtime-sized virtual ranges; exported cores
contain their layouts and capacity bounds without cache payloads.
Engram indexing runs in the graph over committed history and candidate tokens.
The three preceding tokens live in continuation state, including reused prefixes.
DSpark proposals, target verification, and accepted-state commit use the shared
native speculative contract; Helios contains no DSpark model implementation.

The optional preparation flags `--draft-head-quantization nvfp4` and
`--markov-head-quantization nvfp4` select independent NVFP4 copies of the draft
vocabulary head and Markov output projection. Both use BF16 activations; the
Markov kernel's BF16 output is widened to FP32 before bias addition. Target
verification retains the checkpoint head. Omitting these flags preserves the
checkpoint precision. Each selection requires tuning, capture, and core export;
it cannot change an existing core at serving time. The same options apply to
the DeepSeek V4 Flash recipe. Quantization changes proposal probabilities and can
change acceptance and throughput; measure both separately and together.

DeepSeek V4.1 also accepts `--draft-head-quantization mxfp8` for an E4M3
proposal head with one power-of-two scale per 32 weights. The recommended
default is checkpoint precision: omit `--draft-head-quantization` to select it.
Use `--draft-head-quantization mxfp8` when reducing draft projection bandwidth
is useful while retaining BF16 activations, target checkpoint weight storage,
and the checkpoint Markov projection. It retains a separate quantized copy in
addition to the target weights, using more GPU memory. The initial weight
estimate excludes the extra copy;
preparation reports the actual allocation and sizes cache backing after loading.
It changes the proposal distribution and seeded text;
verification must use the actual proposal probabilities. Rebuild the core
when changing this preparation option.

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 \
  --draft-head-quantization mxfp8
```

DeepSeek V4.1 also accepts `--markov-head-quantization fp8`. It stores the draft
Markov output weights as E4M3 values with one FP32 reconstruction scale per
vocabulary row. The flag is independent of `--draft-head-quantization`; omit it
to retain checkpoint precision. Both the fused batch-one and wider prepared
Markov paths form FP32 transition scores, and the proposal draw and retained
rejection distribution use those same scores. Target vocabulary weights remain
BF16 and target logits remain FP32. Row-scaled FP8 is lossy draft arithmetic,
so seeded text and acceptance may change. To prepare NVFP4 draft vocabulary
weights together with FP8 Markov weights while retaining the recipe's other
defaults, run from the repository root:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8
```

Use an ordinary export when first changing either head's weight format.
`--reuse-weights` trusts the previous core's weight bytes, while
`--no-weights` requires the exact changed payloads to be cached already.

`--vocabulary-parallel-sampling` keeps DeepSeek V4.1 proposal and verification
probabilities on their vocabulary-owning GPUs. Only normalization statistics,
selected-token probabilities, and residual winners cross ranks. The default is
disabled. DeepSeek V4.1 requires TP4 for this option; its TP3 gather is unavailable.
The option requires positive learned draft depth and supports BF16 or
row-scaled FP8 Markov weights; NVFP4 Markov weights are unsupported. Target
vocabulary weights and logits retain BF16 and FP32 precision. Full softmax and
greedy targets are supported; top-k, top-p, and min-p filtering must remain
disabled, as in the recipe's default policy. Raw generation logprobs and grammar
constraints remain available. Block rejection changes seeded output relative to
the full-vocabulary serial sampler.

For a TP4, single-request configuration with seven drafts, run:

```sh
.venv/bin/python -m ignition export deepseek-v4.1-flash --gpus 0,1,2,3 \
  --max-concurrency 1 --mtp-draft-tokens 7 --speculative-token-capacity 8 \
  --prefill-chunk-size 4096 --expert-scale-compression native --mla-compute-mode bf16 \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8 \
  --vocabulary-parallel-sampling
```

Use a fresh weight export when first enabling this option: the Markov head's
stored vocabulary partition changes. Qualified: complete-model serving at TP4
with one concurrent request. Not qualified: higher concurrency.

## DeepSeek V4 Flash

DeepSeek V4 Flash uses `local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`, including its
vision encoder and checkpoint-integrated DSpark model. The `deepseek-v4-flash`
alias prepares five draft tokens by default, with adaptive verification. It
accepts images within its image-token budget and has no offloaded embedding tables.
Exports use the native DeepSeek V4 prompt encoder, carry only the tokenizer asset,
and bind the atomic `<｜deepseek_image｜>` placeholder as token 129264.
Both native DeepSeek encoders default to thinking enabled and high effort, accept
`low`, `high`, `xhigh`, and `max`, and reject `drop_thinking`, assistant
continuation, and `add_generation_prompt=false`. DeepSeek V4 rejects numeric
effort. DeepSeek V4.1 also accepts integer scores from 1 through 100 in
`reasoning_effort` or `chat_template_kwargs.reasoning_effort`; these are prompt
hints rather than token budgets. See [reasoning controls](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md#reasoning-sampling-and-usage)
for request examples and named-level mappings. System-prefix caching
derives reusable token prefixes from the official encoder's rendered conversations.
Cores that carry a Jinja template instead of prompt-encoder metadata render
with that template and require both tokenizer and template assets.
Use two or four available GPUs for preparation and serving:

```sh
.venv/bin/ignition export deepseek-v4-flash --gpus 0,1,2,3
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/deepseek4-tp4.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/deepseek4-tp4.safetensors \
  --gpus 0,1,2,3
```

The 160 GB checkpoint exceeds one DGX Spark's memory, so Spark serving runs
tensor-parallel across two or four hosts, one rank per host, reducing through
RoCEnante over their ConnectX-7 ports. One runtime carries the hidden and
prefill reductions, the vocabulary gathers, the DSpark Markov gather, and the
sampling broadcasts. Multi-host export requires the checkpoint in rank zero's
hub cache at the declared revision; it does not download. On rank zero, whose
preparation address is `10.200.0.12`:

```sh
.venv/bin/ignition export deepseek-v4-flash --ranks 2 \
  --rendezvous 10.200.0.12:29630 --gpus 0 --max-concurrency 16
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/deepseek4-spark-tp2.safetensors
```

On the peer:

```sh
.venv/bin/ignition join 10.200.0.12:29630 --rank 1 --ranks 2
```

Four Sparks use `--ranks 4` and join peer ranks 1 through 3. Serve through
`flare orbit run spark1:/data/flare-runtime/deepseek4-spark-tp2.safetensors --cluster sparks`,
following the [multi-host guide](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for preparation authentication
and rank placement. On GB10, a TP2 core with sixteen concurrent requests
and 8192-token chunks allocates 85.3 GiB per rank and, at the default 4 GiB
reserve, 14.4 GiB of KV cache. Image requests and four-Spark TP4 have not
been run on GB10.

V4 uses 256-token logical pages containing 64 C4 latent records with an FP8
retrieval index, or two C128 latent records with dense history attention. Each latent page
stores FP8/BF16 payloads followed by its own scale footer. Continuation rows
preserve the complete 128-token compression interval, C4 overlap, sliding
windows, partial pages, and DSpark context. Only accepted tokens update the
continuation state. Bidirectional image spans stay within one prefill chunk;
the scheduler shortens a preceding text chunk when necessary. Image preprocessing,
feature delivery, text execution, and output parsing all run natively in Helios.
Cores with 128-token V4 pages are incompatible and must be re-exported.

## MiMo V2.6 Pro MOPD

MiMo V2.6 Pro MOPD uses `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` with checkpoint
MXFP4 experts, block-FP8 dense projections, and BF16 draft and vision weights.
The `mimo-v2.6-pro-mopd` alias prepares text, images,
and seven DFlash draft tokens with adaptive verification. Audio is not prepared.
The recipe supports two, four, or eight GPUs. This example selects eight:

```sh
.venv/bin/ignition export mimo-v2.6-pro-mopd --gpus 0-7
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/mimo-v26-pro-mopd-tp8.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/mimo-v26-pro-mopd-tp8.safetensors \
  --gpus 0,1,2,3,4,5,6,7
```

Global attention uses paged KV storage; continuation rows retain sliding-window
KV, partial pages, and accepted DFlash context. DFlash consumes selected target
layer features and predicts an eight-position block containing the pending
token and seven proposals. Helios uses the shared speculative execution contract;
draft modeling and state updates are captured by Ignition. The vision encoder
publishes compact image features for causal text prefill. Loading with
`--mtp-draft-tokens 0` selects ordinary execution without draft-state updates.
Image resize bounds and normalization come from the checkpoint's
`preprocessor_config.json` and are packaged for the native frontend.

## MiMo V2.6 Flash RL

MiMo V2.6 Flash RL uses `XiaomiMiMo/MiMo-V2.6-Flash-RL` at revision
`f657ba2f7d24c9adc5730675baaa2d34de878a49`, a 48-layer, 256-expert sibling of
MiMo V2.6 Pro MOPD with the same checkpoint formats, chat template, tokenizer,
and DFlash draft structure. Its global-attention layers store four KV heads and
its sliding-window layers eight, and its fused-QKV projections are stored as four
checkpoint shards, so the `mimo-v2.6-flash-rl` alias prepares two or four ranks.
The alias prepares text, images, and seven DFlash draft tokens with adaptive
verification; audio is not prepared. The API advertises the model as
`MiMo-V2.6-Flash-RL`.

The 173 GB checkpoint exceeds one DGX Spark's memory, so Spark serving runs
tensor-parallel across two hosts, one rank per host, reducing through RoCEnante
over their ConnectX-7 ports. Multi-host export requires the checkpoint, including
its `dflash/` directory, in rank zero's hub cache at the declared revision; it
does not download. The example prepares sixteen concurrent requests with
8192-token prefill chunks on two Sparks, following the
[multi-host guide](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for preparation authentication and rank
placement. `--lock-gpu-clocks` needs root or passwordless `sudo` for
`nvidia-smi` on both hosts; omit it otherwise. On rank zero, whose preparation
address is `10.200.0.12`:

```sh
.venv/bin/ignition export mimo-v2.6-flash-rl --ranks 2 \
  --rendezvous 10.200.0.12:29630 --gpus 0 --max-concurrency 16 \
  --prefill-chunk-size 8192 --native-dense-activations \
  --autotune-effort audit --lock-gpu-clocks
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/mimo-v26-flash-rl-spark-tp2.safetensors
```

On the peer:

```sh
.venv/bin/ignition join 10.200.0.12:29630 --rank 1 --ranks 2
```

A `[models."mimo-v2.6-flash-rl"]` section with `max_concurrency = 16` in the
[configuration file](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#33-configuration-file) makes that capacity the
host's default; the chunk size and tuning options are command-line flags.

Serve the core through `flare orbit run` with a two-node cluster whose
first node holds the core, or from both hosts directly:

```sh
flare orbit run spark1:/data/flare-runtime/mimo-v26-flash-rl-spark-tp2.safetensors \
  --cluster sparks --name mimo --host 0.0.0.0

./flare/target/release/flare run /data/flare-runtime/mimo-v26-flash-rl-spark-tp2.safetensors \
  --rank 0 --rendezvous maxwell:29800
./flare/target/release/flare run --rank 1 --rendezvous maxwell:29800
```

Orbit sends the peer its rank's data once over the ConnectX-7 link, about
88 GB, before loading starts.

On one host with two or four GPUs, select them with `--gpus` as for the Pro
checkpoint. On GB10, a TP2 core with sixteen concurrent requests and
8192-token chunks loads 93.9 GiB per rank and, at the default 4 GiB reserve,
9.9 GiB of KV cache. Image requests have not been qualified on GB10.

## Step-5 Preview

Step-5 Preview uses `stepfun-ai/Step-5-Preview-NVFP4`. The
`step5-preview-nvfp4` alias prepares text, images,
and three causal MTP draft tokens with adaptive verification on four, eight, or
sixteen GPUs. Checkpoint NVFP4
routed experts use W4A4. Routed experts declared BF16 in checkpoint metadata
are converted to NVFP4 during loading and use b12x W4A16 with BF16 activations;
the converted weights are retained in captured graphs and exported cores.
Shared, dense, and MTP MLP gate/up weights are packed and converted to MXFP8
during loading. Target-model projections select BF16 or quantized activations
through autotuning. MTP projections retain BF16 activations to bound rounding
error through the predictor feedback chain. Down and attention projections remain
BF16, with FP32 residual accumulation. Paged and sliding-window
K/V, including MTP windows, use FP8 E4M3 with unit descales;
sliding attention consumes live candidates in BF16 before committing them to FP8 history;
Q/K normalization and rotary computation retain their BF16 rounding before the
FP8 store. With CSF scales and shared scratch, the concurrency-16/MTP3 graph
catalog, including vision, fits on four RTX PRO 6000 Blackwell GPUs. This
memory-constrained example limits speculative target rows to 16 and selects
fixed-width serving, with width-one execution at batches that cannot fit wider
verification. The recipe defaults are concurrency 32, 128 target rows, and
adaptive verification:

```sh
.venv/bin/ignition export step5-preview-nvfp4 --gpus 0,1,2,3 \
  --max-concurrency 16 --no-mtp-adaptive-verification \
  --speculative-token-capacity 16 --expert-scale-compression csf
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/step5-tp4-mtp3-c16-fp8kv.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/step5-tp4-mtp3-c16-fp8kv.safetensors \
  --gpus 0,1,2,3
```

`--expert-scale-compression csf` compresses all Step-5 routed-expert block
scales losslessly during loading. Both checkpoint W4A4 experts and converted
W4A16 experts use CSF, retaining their activation modes. Serialized layers share
one pair of expansion buffers, whose contents are zero-initialized on export.
One transient loading pool reuses conversion scratch across layers and retires
after weight loading, retaining live weights for graph export. The separate
graph-capture pool remains alive. Vision, prefill, decode, and draft activations
reuse typed graph buffers. MTP feedback, sampling, metadata, and resume scratch
reuse a separate buffer pool across graph variants, with disjoint buffers within
each graph. Sequential predictors share their norm-concatenation output. Kernel
workspaces use the shared operator arena, with separate slices for overlapping
expert branches. Compiler-created intermediates use one shared CUDA graph pool.
The memory plan estimates 6% lower resident weight storage; actual memory depends
on encoded exceptions and is reported after loading. Larger concurrency requires
separate preparation and memory validation.

Sliding attention keeps a 512-token continuation window. Sparse attention uses
128-token logical pages containing FP8 keys and values and an FP8 retrieval
index for eight-token regions. Continuation rows also preserve partial index
regions and accepted MTP state. Accepted target tokens, hidden states, and embeddings
remain in continuation storage until the following round consumes them in three
packed predictor passes. Candidate KV never enters committed predictor windows.
Region scoring, selection, and attention use
b12x kernels. Attention output gating is fused into the direct output or split
merge store, preserving BF16 rounding of attention and sigmoid before their
product. SwiGLU clamps the gate after SiLU. Helios manages these resources
through the shared cache and speculative execution contracts. The perception encoder
prepares 504-pixel local crops and a 728-pixel overview. Serving defaults follow
the model card: temperature 1, top-p 0.95, no top-k filter, and neutral penalties.

One-shot TP reductions within the channel's byte capacity fuse the residual
update and zero-centered RMSNorm into the collective. A bounded resident grid
retains row ownership across ranks while processing multiple rows per block.
The collective preserves FP32 residual storage and BF16 normalized outputs.
Attention and dense MLP projections enter the fused
collective directly as BF16; routed MLP updates enter as FP32. Attention and dense
MLP reductions round to BF16 before residual addition; routed MLP reductions retain
FP32. MLP reductions consume the following layer's input-normalization weight.
The final target and predictor MLPs
retain their separate final residual update. DMA prefill and hierarchical
collectives use separate reduction and normalization kernels.

## Kimi K3

Kimi K3 uses the local `/data/models/Kimi-K3-MXFP4-CSF` checkpoint. The
`kimi-k3-mxfp4-csf` alias prepares text generation, reasoning, XTML tool calls,
and images on sixteen GPUs. It preserves MXFP4 experts
with compressed scales, BF16 projections, and FP32 KDA recurrent state.
Its 93-layer decoder combines KDA, unrotated latent attention, attention
residuals, and latent SiTU experts. Red Hat DSpark uses
`RedHatAI/Kimi-K3-speculator.dspark` revision
`38a88101e0d46bb22134b9da340f381b954d40d4`, downloaded to the Hugging Face hub
cache (or `[paths].hub_cache`), and defaults to seven draft tokens per round.
A target checkpoint may instead carry that draft in its `dspark/` directory;
`kimi-k3-dspark` selects this layout at `/data/kimi-k3-dspark`.
The `kimi-k3` alias selects `moonshotai/Kimi-K3` at revision
`2496450e92e425c886db095102a52a6682ca3970` from the Hugging Face hub; its
native MXFP4 block scales are compressed while loading.

For Kimi K3, `--online-mxfp8` converts KDA input, forget-gate, and output
projections; MLA latent/gate, query, and output projections; shared
expert gate/up and down projections; and both tensor-parallel layouts of the
MoE latent down projection and its latent up projection. Activations remain
BF16. MLA's batched key/value projections, routers, the first dense MLP,
embeddings, vocabulary head, and vision encoder retain checkpoint
precision. DSpark converts its context projection, attention outputs, and MLPs.
Shared and routed experts keep disjoint
kernel scratch when their execution overlaps.

This example limits concurrency to four and enables online MXFP8 conversion;
image concurrency follows the four-request limit:

```sh
.venv/bin/ignition export kimi-k3-mxfp4-csf --gpus 0-15 \
  --max-concurrency 4 --online-mxfp8
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/kimi-k3-mxfp4-csf-tp16-c4-images-redhat-dspark-7-mxfp8.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/kimi-k3-mxfp4-csf-tp16-c4-images-redhat-dspark-7-mxfp8.safetensors \
  --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

The draft consumes AttnRes mixtures entering target layers 24, 48, 72, 88,
and 92, before input normalization. Its five causal Qwen3 layers use
2,048-token BF16 key/value windows. An anchor followed by mask tokens produces
seven proposals; each preceding proposal conditions the Markov bias.
Ignition samples proposals and uses adaptive target verification widths,
without the draft's confidence head. The
[Red Hat model card](https://huggingface.co/RedHatAI/Kimi-K3-speculator.dspark)
reports eight-token probabilistic proposals with block rejection sampling,
which differs from this execution configuration. Only accepted target features
update draft windows; KDA verification commits the accepted recurrent prefix.
Loading with `--mtp-draft-tokens 0` selects ordinary execution; exporting with
`--no-mtp` excludes draft weights and state.

Target FP8 MLA latent records occupy 128-token pages.
With context parallelism across sixteen ranks, concurrency four, and a
4096-token prefill chunk, preparation backs ten logical KV pages. Kernel
tuning backs five continuation rows: one null row and four live rows.
Complete-forward warmup and capture also back four snapshot destinations.
Retaining CUDA graph handles for export does not expand this working set.
Native core loading sizes serving caches from available device memory;
in-process diagnostic serving limits admission to physically backed storage.
Continuation rows preserve KDA
convolution and recurrent state, DSpark key/value windows, partial latent pages, and the normalized
last hidden state. The MoonViT encoder publishes hidden-column-sharded features
for causal text prefill, with storage for 65,536 patches per active feature
window. Conversations can consume multiple windows through chunked prefill.
XTML encoding distinguishes protocol tokens from literal marker text.
Serving defaults follow the model card's agentic sampling recommendation:
temperature 1, top-p 1, no top-k filter, and neutral penalties. Reasoning is
always enabled; requests to disable thinking are ignored without an error.
Effort defaults to `max`; requests can select `low`, `high`, or `max` and
override sampling defaults. Preserve assistant reasoning in conversation history.

## Kimi K3.1 Pro

The `kimi-k3.1-pro` alias selects
[`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` on sixteen GPUs on one host.
The recipe supports token-interleaved context parallelism across those sixteen ranks.
Its 93-layer decoder combines 69 KDA layers with 24 sparse latent-attention
layers, attention residuals, latent SiTU experts, and the MoonViT image encoder.
The checkpoint's native MXFP4 expert weights use losslessly compressed block
scales during preparation. The sparse indexer retains its BF16 checkpoint
projections and LayerNorm weights, including with `--online-mxfp8`.
`--online-mxfp8` converts only the fused target KDA inputs (`q_proj`, `k_proj`,
`v_proj`, `f_a_proj`, `g_proj`, and `b_proj`) by default. Other target projections and
DSpark and DFlash2 draft weights retain checkpoint precision. With DFlash2,
`--online-mxfp8-scope all` converts every eligible target and draft projection, including
attention output/latent projections, shared experts, and MoE latent projections. Omit the
flag to retain checkpoint precision for every projection.
Index queries and keys use neither RoPE nor Hadamard rotation. Head-gate
projection and normalization round in BF16. Query scales round upward to powers
of two; key scales use `max(absmax, 1e-4) / 448` in FP32.
MLA query/KV normalization and indexer LayerNorm use the checkpoint's
`rms_norm_eps` value of `1e-5`.

With compiled forwards, speculation enabled, and `--autotune-effort default` or
`audit`, preparation measures
two complete sparse-candidate exchanges for single-request decode and
verification. One gathers every rank's candidates on every rank; the other
sends each query's candidates to one owner, selects there, and broadcasts only
the selected IDs. Both preserve FP32 score words, cutoff ties and ID order.
The measurement includes packing, transport, selection and replication, and
binds one implementation per row capacity before model capture. The choice is
recorded under `candidate_compositions` in preparation measurements. Prefill
graphs below 4096 rows, multiple-request graphs, and
disabled autotuning retain the replicated exchange. Prefill graphs of 4096 rows
or more use neither exchange; they distribute index queries as described below.
No serving flag or runtime graph change is required.

With the default `--prefill-chunk-size 4096`, the 4096-token prefill graph
stages owner-encoded latent and index history locally, distributes index-query
rows across context ranks, and gathers final selected IDs once per layer.
Stored FP8 records and FP32 index scales are copied byte-for-byte, including
records written by the current chunk. Projection shapes, normalization and
weight formats are unchanged. Smaller captured prefill capacities read from the owning GPUs and also require
peer KV mappings at startup.

During preparation, eligible single-request sparse prefill slices also benchmark
publishing FP32 scores and int32 token IDs into one array per context rank.
Each owner reads complete rows, folds candidates in rank order, and returns
the selected IDs through the existing gather channel. A 128-query slice uses
2 MiB of peer-visible candidate storage per rank. The prepared graph uses the
measured winner between that exchange and gathering all candidates on every rank.

At a 1,048,576-token context limit, latent history contains 576 MiB per rank
and index history contains 132 MiB. These histories are invocation-local tensors.
Index scoring and selected-ID exchange finish before latent history is produced,
so Inductor can reuse their storage when their declared dependencies allow it.
Peer-visible staging and transport buffers remain persistent. The graph-pool
size depends on the compiled schedule and the complete captured graph catalog.
With `--prefill-chunk-size 2048`, a single-request prefill processes 128
queries at a time. Its existing 144 MiB selected-record workspace holds up to
262,144 logical tokens. The first slice copies the visible history into this
workspace when it fits. All slices then address those records by the indexer's
selected token IDs. Longer histories fill the same workspace from the selected
physical slots of each slice. The compiled history-copy regression in
`tests/recipes/test_kimi_prefill_histories.py` checks byte preservation across
page remapping, partial prefixes, empty rows, and repeated graph replay.

Target, draft, and vision forwards allocate activations, verification records,
and operator workspaces inside compilation. Inductor plans their lifetimes, and
serialized graph variants share one CUDA graph pool. Preparation releases
declaration examples and tuning workspace before compilation. Weights, request
state, recurrent and attention caches, completion frames, and image features
retain explicit storage across graph boundaries.

MoonViT attention rotates Q and K in the packed QKV projection and passes its
strided Q/K/V views directly to attention. Tuning fixtures preserve those views
in one private backing allocation, with a shared host seed for restoration.

Kimi K3.1 Pro uses the
[`Inferact/Kimi-K3.1-Pro-DSpark-preview`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark-preview)
draft at revision `6a2ef20a05efe88aabbf9ecaa12d020c3b0edf94`, downloaded into the
Hugging Face cache. A target checkpoint may carry the same draft format in its
`dspark/` directory. Kimi K3's Red Hat draft is incompatible. Export with
`--no-mtp` to omit draft weights and state. Images are enabled unless
`--language-model-only` is selected. The export command uses online MXFP8
projection conversion to leave more memory for preparation and serving caches.

```sh
ulimit -Sn 65536
.venv/bin/ignition export kimi-k3.1-pro --gpus 0-15 \
  --max-concurrency 8 --speculative-token-capacity 64 \
  --online-mxfp8 --autotune-effort default --compile-workers 16
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/kimi-k3.1-pro-tp16-c8-images-dspark.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/kimi-k3.1-pro-tp16-c8-images-dspark.safetensors \
  --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

Forward compilation is enabled. The 64-token speculative capacity accommodates
eight requests at verification width eight, including each pending token.
The separate packed speculative graph budget defaults to 64.

To use the five-layer grouped-query [Inferact DSpark draft](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark/tree/e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f),
select `--speculative-method dspark`. The default uses the full-context preview draft described above.
Ignition loads the pinned grouped-query checkpoint from the Hub or an embedded `dspark/` directory.
Each grouped-query layer retains its 2,048-token sliding window in continuation state. The draft
uses the target embedding and vocabulary head when its checkpoint omits them.

```sh
ulimit -Sn 65536
.venv/bin/ignition export kimi-k3.1-pro --gpus 0-15 --max-concurrency 1 --image-concurrency 1 \
  --prefill-chunk-size 2048 --speculative-method dspark --mtp-draft-tokens 7 \
  --speculative-token-capacity 32 --speculative-graph-budget 16 --online-mxfp8 --online-mxfp8-scope all \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8 --autotune-effort default
```

Both heads default to checkpoint BF16. The example keeps the target vocabulary projection in BF16
and prepares a separate NVFP4 draft head. Select `--draft-head-quantization mxfp8` for an MXFP8
draft head. The FP8 Markov option stores the complete row-scaled transition matrix on each rank
so the single-request sampler can compute consecutive proposals without a vocabulary exchange at
each position. With `--online-mxfp8-scope all` the grouped-query draft also converts its QKV and
accepted-context K/V projections.

Each sparse-attention layer stores 128 E4M3 latent records and 128 index records
per local page. Each index record contains 128 E4M3 values and one FP32 scale;
two 64-record index subpages share the latent page's logical allocation.
With sixteen-way context parallelism, a logical page covers 2,048 global tokens
and uses 2,174,976 bytes per rank across all attention layers. A continuation row
uses 30,275,328 bytes per rank, preserving KDA state, partial latent and index
pages, and the final normalized hidden vector. The declaration's weight estimate
uses Kimi K3's matching target layouts plus replicated indexer weights. Graph
memory remains a preparation planning allowance until graphs are captured.

Inferact's five-layer draft uses causal full-context MLA, even though the target
uses sparse attention. It consumes the residual block sums after zero-based
target layers 75, 79, 83, 87, and 91. These differ from the learned AttnRes
mixtures used by Kimi K3's draft. The target supplies the embedding and vocabulary
head. Seven proposal positions contain the pending token followed by masks;
the rank-512 Markov head conditions each sampled proposal on the preceding token.
The confidence head is not executed; serving chooses among the prepared target
verification widths using observed costs and acceptance.

Draft RoPE uses interleaved YaRN with factor 32, theta 1,000,000, and the original
32,768-position range. The checkpoint's explicit `attn_factor` cancels its YaRN
cosine/sine magnitude gain. The rotary gain is therefore one. Implementations
that omit `attn_factor` do not have the same rotary arithmetic.

Each draft layer stores accepted target context as 1,152-byte BF16 latent records,
interleaved across the sixteen context ranks. Proposal records use separate
scratch pages and causal attention; they never require speculative suffix pages
in the persistent draft cache. Only accepted target features populate that cache.
With seven drafts, logical pages use 2,912,256 bytes per rank and continuation
rows use 33,238,272 bytes, including KDA verification history and partial draft
pages. Prefix snapshots preserve the complete draft history. Loading a draft
core with `--mtp-draft-tokens 0` selects its ordinary generation graphs.

### DFlash2 proposals

Select `--speculative-method dflash2` to use
[`RadixArk/Kimi-K3.1-Dflash2-Preview`](https://huggingface.co/RadixArk/Kimi-K3.1-Dflash2-Preview)
at revision `ea257b38a8ee755b65287bb8ccd0938b519ce26b`. Ignition downloads that
draft when needed, or loads the same format from the target's `dflash2/`
directory. Omitting the method keeps the Inferact DSpark configuration above.
Both methods require sixteen target/context ranks.

This exports a core with four request slots, four image slots, and a
4096-token prefill chunk:

```sh
ulimit -Sn 65536
.venv/bin/ignition export kimi-k3.1-pro \
  --gpus 0-15 --speculative-method dflash2 --mtp-draft-tokens 7 \
  --max-concurrency 4 --image-concurrency 4 --prefill-chunk-size 4096 \
  --speculative-token-capacity 32 --speculative-graph-budget 16 \
  --online-mxfp8 --autotune-effort default --compile-workers 32
```

DFlash2 consumes its checkpoint-declared AttnRes feature taps, applies grouped
block convolutions and a candidate selector, and uses block-causal MLA over
the declared sliding window. Accepted context records occupy a separate FP8
ring; speculative records remain in scratch. Rollback and prefix snapshots
therefore preserve the accepted window without committing rejected proposals.
These state and feature contracts differ from Inferact DSpark's residual-block
taps and full-context BF16 cache; the two draft formats are not interchangeable.
With seven drafts, each continuation row uses 35,450,112 bytes, including five
1024-token latent rings. Target cache pages retain their 2,174,976-byte size.

The body and shared target vocabulary head remain BF16 with the default
KDA-input-only online conversion. `--draft-body-quantization mxfp8` converts
eligible DFlash2 body context, attention latent/query/output, and MLP projections
independently of target conversion; it does not require `--online-mxfp8`.
`--online-mxfp8-scope all` also converts these body projections together with the
broader target conversion described above. Normalization, convolution,
candidate-selector, and absorbed key/value weights retain their precision.
An explicit `--draft-head-quantization mxfp8` or `nvfp4` prepares a separate
proposal-head copy; it does not convert the target head. Preparation rejects
body or head conversion for the Inferact DSpark draft. Quantized draft weight
storage and the effect on acceptance must be evaluated for the workload. The
example keeps the BF16 body and head.

Qualified by checkpoint-backed numerical tests: MLA attention and
accepted-context projection. To validate TP16 graph replay of the draft body and
vocabulary projection against eager execution, run `tools/kimi31_draft_probe.py`;
it executes the selector hidden projection without checking its values or
forming selector shortlists. Not qualified: complete speculative rounds,
acceptance quality, and native core serving.

Serving defaults follow the
[model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro#3-evaluation-results):
temperature 1, top-p 0.95, no top-k filter, and neutral penalties. Reasoning effort
defaults to `max`, with `low`, `high`, and `max` request values. Preserve assistant
reasoning in conversation history.

## MiniMax M3.1 Flash

The `minimax-m3-1-flash` alias selects
[`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)
at revision `9e7ebacac350497ad4a1272a2e817639bf11561c`. Preparation uses four
SM120/SM121 GPUs, MXFP8 projections, NVFP4 routed experts, and FP8 target,
indexer, and DSpark caches. Sampling defaults are temperature 1.0 and top-p
0.95, following the model card.

DSpark defaults to 32 concurrent requests, five draft tokens,
a 128-row physical target capacity, a 64-graph packed budget, and GPU causal
prefix allocation. Each packed graph generates proposals, allocates prefixes,
verifies the admitted tokens, and commits accepted state. Width-one graphs
preserve draft context. `--speculative-token-capacity` and
`--speculative-graph-budget` control the same shared catalog geometry described
under DeepSeek V4.1.

Ignition applies `hyperflare_recipes/recipes/minimax_m3/assets/chat_template.patch.json`
to the downloaded checkpoint template. The annotated result preserves the pinned upstream template byte for byte after removing message
marks. It retains the upstream adaptive-thinking behavior and XML tool syntax.
Vision preparation includes temporal patch duplication and spatial patch
merging; `--language-model-only` omits the vision encoder. Optional
`--expert-scale-compression csf` losslessly compresses expert scales and shares
their expansion scratch across routed layers. Planning retains the native
weight budget for this encoding; loading reports its actual allocation.

```sh
.venv/bin/ignition export minimax-m3-1-flash --gpus 0-3
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/minimax-m3.1-flash-tp4.safetensors
flare-cli/target/release/flare run /data/flare-runtime/minimax-m3.1-flash-tp4.safetensors --gpus 0,1,2,3
```

## Inkling 2 Small NVFP4

The `inkling-2-small-nvfp4` alias selects the local checkpoint
`/data/models/Inkling-2-Small-NVFP4`. Preparation requires four SM120 GPUs on
one host, or four SM121 GPUs with one rank per host, and the bundled DSpark
weights in `mtp.safetensors`. Target experts retain the
checkpoint's static NVFP4 scales, with A4 activations for prefill and A16
activations for decoding and speculative verification. DSpark uses MXFP8
feed-forward projections and BF16 attention and recurrent state. Target and
draft attention use b12x. The pinned FlashInfer dependency provides relative
bias, private paged-attention tails, and explicit expert activation selection.

The recipe declares a 1048576-token context, a default of eight concurrent
requests (maximum 32), 4096-token prefill chunks, and seven draft tokens per
round. Adaptive packed verification defaults to a 128-token capacity (at most
64 packed target rows at the default eight-request concurrency) and a 64-graph
budget, plus width-one graphs that preserve DSpark context. The vision encoder
accepts padded 20-pixel
patches, merges each 2-by-2 group, and supports four images per request and
four concurrent image requests. Native TMLv0 encoding and parsing provide
reasoning, tool calls, and structured responses. Sampling defaults are
temperature 1.0 and top-p 1.0; the prompt encoder defaults to reasoning effort
0.9 when the request does not specify one.

Export with default tuning and Torch compilation:

```sh
ulimit -Sn 65536
.venv/bin/ignition export /data/models/Inkling-2-Small-NVFP4 \
  --gpus 0,1,2,3 --max-concurrency 8 --image-concurrency 4 \
  --prefill-chunk-size 4096 --mtp-draft-tokens 7 \
  --speculative-token-capacity 64 --speculative-graph-budget 64 \
  --autotune-effort default
```

Pass the printed `Exported cache entry` path to `flare run`:

```sh
flare-cli/target/release/flare run CACHE_ENTRY --gpus 0,1,2,3 \
  --mtp-draft-tokens 7 --no-history-drafts
```

On four RTX PRO 6000 Blackwell Max-Q GPUs, this configuration compiled and
captured all 130 graphs and passed native text, eight-request concurrency,
streaming, prefix reuse and branching, tool, structured-response, and multi-image
tests at the default reasoning effort. The captured graph pool uses 1580 MiB
per GPU. Native loading used 85.72 GiB per GPU and allocated 1761280 aggregate
KV-token slots. Admission is bounded by that shared pool as well as the declared
per-request context limit. A raw completion
with 1048575 repeated input tokens and one generated token passed the context
capacity check; an over-limit prompt was rejected. Run the default-effort
serving checks with:

```sh
FLARE_RUN_CUDA_TESTS=1 FLARE_INKLING2_TEST_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m pytest tests/server/test_inkling2.py -k default-effort -q
```

Each rank holds a quarter of the 344 GB checkpoint, so four-host DGX Spark
serving runs one rank on each of four GB10 (SM121) hosts, reducing through
RoCEnante over their ConnectX-7 ports. Ranks on one host reduce FP32 partial
sums; ranks on separate hosts round each partial sum to BF16 before the
reduction, because RoCEnante reduces BF16. One runtime carries the hidden
reductions, the vocabulary gathers of FP32 logits as BF16 column pairs, the
sampling and log-probability gathers, and the sampling broadcasts. Multi-host
export requires the checkpoint directory on rank zero only; peers read their
tensor ranges from it.

The 32-request, 8192-token configuration was qualified on four DGX Sparks
(the recipe defaults `--speculative-token-capacity` to 128, matching this
export). On rank zero, whose preparation address is `10.200.0.13`, with
`[memory] reserve = "4G"`:

```sh
ulimit -Sn 65536
.venv/bin/ignition export /data/models/Inkling-2-Small-NVFP4 \
  --ranks 4 --rendezvous 10.200.0.13:29630 --gpus 0 \
  --max-concurrency 32 --image-concurrency 4 \
  --prefill-chunk-size 8192 --mtp-draft-tokens 7 \
  --speculative-token-capacity 128 --speculative-graph-budget 64 \
  --autotune-effort default
```

On each peer, with its rank from 1 through 3:

```sh
.venv/bin/ignition join 10.200.0.13:29630 --rank 1 --ranks 4
```

Serve with `flare run CACHE_ENTRY --rank 0 --rendezvous 10.200.0.13:29800
--gpus 0 --mtp-draft-tokens 7 --no-history-drafts --memory-limit=-0G` on rank
zero and `flare run --rank R --rendezvous 10.200.0.13:29800 --gpus 0` with the
same serving options on each peer. `--memory-limit=-0G` replaces the exported
4 GiB reserve, so the cache takes everything outside the integrated-memory
allowances, which leave about 8 GiB available on each host. Follow the
[multi-host guide](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for preparation authentication, rank
placement, and publisher acceptance. Hosts that share a switch need neither
`--roce-ring` nor `--roce-chain`.

Disk: rank zero holds the complete core, 351 GB for this configuration. Each
peer needs about 87 GB for the payloads it prepares and another 87 GB for the
rank core it receives when serving; the prepared payloads can be removed after
export. Drop the page cache on every host before export and before serving so
cached checkpoint and peer rank-core files do not exhaust unified memory.

On four DGX Sparks (GB10, SM121, 121 GiB each) joined by a switch, with one
pair also cabled directly, this configuration compiled and captured all 152
graphs in 1 h 26 min. The lowest available memory during export was 11.5 GiB on
rank zero and 12.5 to 13.1 GiB on the peers; the captured graph pool uses
2840 MiB per rank. Native loading used 90.1 to 90.2 GiB per rank and, with
`--memory-limit=-0G`, allocated a 16.5 GiB cache: 3,252,224 KV-token slots and
106 shared snapshot slots, limited by memory, leaving 7.8 to 8.3 GiB available
per host after loading and at least 7.6 GiB during 32 concurrent requests. With
the exported 4 GiB reserve the cache is 12.4 GiB, 2,392,064 KV-token slots and
78 snapshot slots, with 12.0 to 12.5 GiB available. The service passed the
seven default-effort tests of `tests/server/test_inkling2.py`, 32 concurrent
requests, streaming, and an 18,832-token prompt with a 2048-token output limit,
with no change in the RoCE loss counters. A core without drafting and vision,
prepared for one request with 512-token chunks, loaded 82.9 GiB per rank and
passed text, streaming, and a 7,150-token prompt. Not run: single-host SM120
preparation after the multi-host changes or at 32 concurrent requests,
effort-zero tests on Sparks, `--roce-ring`, `--roce-chain`, and a numerical
comparison of BF16 cross-host reductions against single-host FP32 output.

## Inkling 2 Mini

The `inkling-2-mini` alias selects
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7)
at revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`.
The public checkpoint declares `Inkling2LoopForConditionalGeneration` and
`model_type: inkling2_loop`.
Mini reads its per-layer NVFP4/MXFP8 formats from `hf_quant_config.json`.
The recipe targets one SM120 or SM121 GPU (qualified on GB10 SM121; SM120 is
untested) and prepares text, vision, and the bundled DSpark drafter.
`--language-model-only` omits vision; `--no-mtp` omits drafting.

Mini stores 24 target layers. Layers 6 through 17 execute three times, for 48
layer visits. Each visit owns separate KV and short-convolution histories in
the continuation contract. Every repeated core pass starts from the prelude's
residual state and blends messages from the previous pass through fused
cross-pass routing and low-rank message-gate kernels. Sliding-window KV ring
staging/retention and attention-residual mixture-normalization also execute as
fused Triton kernels. Prefix restore preserves all three passes' histories.
The Rust runtime uses the existing continuation and paged-KV storage contracts.

The vision encoder retains its BF16 weights and projects merged patches to
Mini's 2304-channel text width. DSpark retains the three-layer BF16 sidecar by
default, mixes target taps at unfolded visits 5, 23, 41, and the final
normalized output, and proposes up to seven tokens. Optional
`--draft-head-quantization` (`nvfp4` or `mxfp8`) and
`--markov-head-quantization` (`nvfp4`) quantize the DSpark proposal heads
during preparation while leaving target weights unchanged. Draft KV and
recurrent context are part of the shared continuation contract. Mixed exports
include both speculative and plain graphs, selected at load with
`--mtp-draft-tokens 7` or `--mtp-draft-tokens 0`.

Expert layers 0 through 19 retain NVFP4 weights and four-or-six activation
quantization with complete per-token maxima. Layers 20 through 23 retain
MXFP8 weights and nearest E4M3 activations with upward-rounded UE8M0 block
scales. Both formats apply route weights before intermediate BF16 rounding
and quantization. Attention, dense projections, and routing use prepared
FlashInfer/b12x operations; the expert arithmetic is prepared Triton code.
All kernels are captured before export and replay without Python in Helios.

Export the pinned release and serve it on a Spark:

```sh
.venv/bin/ignition export inkling-2-mini --gpus 0 \
  --max-concurrency 8 --prefill-chunk-size 8192 --autotune-effort default \
  --compile-workers 6
flare-cli/target/release/flare run CACHE_ENTRY --gpus 0 \
  --prefix-cache-memory 2G --embedding-table-storage ram \
  --mtp-draft-tokens 7
```

`CACHE_ENTRY` is the path printed by export. The recipe declares a
1,048,576-token logical context; available shared cache memory also bounds
admission. Mini's sampling defaults are temperature 1, top-p 1, no top-k
filter, and neutral penalties. TMLv0 prompt encoding defaults to reasoning
effort 0.9.

On one GB10 SM121 GPU (SM120 is untested), an exported native core at Mini's
declared defaults (concurrency 8, 8192-token prefill chunks, 64 speculative
target rows) passes all six service tests in `tests/server/test_inkling2_mini.py`
with drafting disabled and with seven fixed drafts.
The tests cover text, streamed reasoning, tools, request isolation, prefix restore
and branching above 8192 tokens, four ordered images across a prefill boundary,
image-prefix reuse, and four concurrent image requests. Fixed-depth drafting
accepts proposed tokens; plain decoding reports zero draft rounds. Adaptive
selection passes the five text, tool, image, and cache tests and accepts drafts
over the suite. Its per-request draft-count assertion is omitted because the
scheduler can choose plain decoding for an individual request.
The lookup test scales its output allowance with prefill capacity so reasoning
can inspect the record list before natural EOS. The image-prefix test first
captures a long system-message anchor to calibrate prefill and snapshot costs,
then requires retention of the image prompt's endpoint. Sequential and concurrent
image requests both allow 2048 output tokens and require natural EOS.

Snapshot and branch-restore tests preserve every visit's state bytes exactly at
consumed endpoints 127, 128, 129, 1025, 4122, 8191, 8192, and 8193, with stable CUDA
allocator counters. DSpark checks cover compiled checkpoint save/restore,
accepted-context updates, recurrent proposal distributions, and combined target
and draft snapshot transfers. The scheduler's timing probes can change decode
capacity within a request, so seeded complete generations can differ across
requests. Against independent vLLM at revision `c25af149`, compiled native Flare
selects the same highest-probability token for 15 short prefixes and 14 prefixes
between 8259 and 8515 tokens, with maximum top-token log-probability differences
of 0.0615 and 0.303, respectively (the long prefixes include reasoning
transitions). On GB10 via `qualify/inkling2_mini_logits.py`, compiled native
Flare with the fused Triton ring, residual, and loop kernels agrees with
compiled native Flare at `c25af149` on 15/15 short prefixes (16 to 512 tokens;
maximum top-token log-probability difference 0.239, mean 0.0959) and 14/14 long
prefixes crossing the 8192-token prefill chunk boundary (8259 to 8506 tokens;
maximum 0.130, mean 0.0431).

NVFP4 and MXFP8 expert checks cover 1, 4, 8, 32, 128, 4096, and 8192 tokens.
At revision `c25af149`, the six-shape synthetic benchmark through 8192 rows
differs from independent vLLM expert fixtures by at most 3.93e-7 relative L2;
`PreparedSiTUExperts` with per-shape tile selection produces 0.0 relative L2
difference against `c25af149` on both NVFP4 and MXFP8 checkpoint experts across
1 to 8192 tokens. Changed-input CUDA graph replay and compiled-forward
save/restore pass for both formats.

On GB10, Mini vision passes native replay for uncompiled, traced, and AOT
forwards at patch capacities 64 and 256, including padded inputs, publication
of image features, and invalid-upload rejection. At revision `c25af149`,
independent vLLM features for five image sizes from 1×1 to 640×320 differ by at
most 0.0326 relative L2; on the same images, vLLM differs from canonical
Transformers eager attention by at most 0.0352, and Flare differs by at most
0.0312. Tests retain the vision suite's canonical-backend spread bounds and
exact replay checks.

Run checkpoint and service qualification separately:

```sh
FLARE_RUN_CUDA_TESTS=1 \
FLARE_INKLING2_MINI_SNAPSHOT=/data/models/Inkling-2-Mini \
FLARE_INKLING2_MINI_REFERENCE=/tmp/mini-experts-reference.safetensors \
  .venv/bin/python -m pytest tests/recipes/test_inkling2_mini.py \
    tests/recipes/test_inkling2_kernels_cuda.py -q
FLARE_INKLING2_MINI_TEST_URL=http://127.0.0.1:8000 \
FLARE_INKLING2_MINI_TEST_DRAFTS=7 \
  .venv/bin/python -m pytest tests/server/test_inkling2_mini.py -q
```

Generate the expert reference file in the vLLM environment containing the
Inkling 2 implementation:

```sh
python qualify/inkling2_mini_reference.py --checkpoint /data/models/Inkling-2-Mini \
  --output /tmp/mini-experts-reference.safetensors
```

The service test requires
an exported core running through `flare run` with prefix-cache retention enabled.
For the draft-acceptance check, serve with `--mtp-draft-tokens 7
--no-mtp-adaptive-verification`, or set the test variable to `0` and serve
with `--mtp-draft-tokens 0`. Omit the draft-count test variable when checking
adaptive selection.
`qualify/inkling2_mini_logits.py` collects next-token probabilities for the same
JSON list of token-ID prefixes on either server, independently of chat rendering.
Generate independent vision features with `qualify/inkling2_mini_vision_reference.py`
in the vLLM environment. Set `FLARE_INKLING2_MINI_VISION_REFERENCE` to its
output and run `tests/recipes/test_inkling2_vision.py`. Native replay tests
require the Heliopause `qualification` Cargo feature. The draft and cache
checks are in `tests/components/test_inkling2_dspark_cuda.py` and
`tests/recipes/test_inkling2_mini.py` with the Mini snapshot variable above.

For expert-kernel iteration, run the component benchmark without preparing a
model catalog or exporting a core:

```sh
.venv/bin/python scripts/benchmark_inkling2_mini_experts.py \
  --snapshot /data/models/Inkling-2-Mini --layers 0 20 \
  --rows 1 4 8 32 128 8192 --seeds 0 1 2 --output /tmp/mini-experts.jsonl
```

The benchmark loads one layer at a time, uses seeded Gaussian BF16 activations,
and selects routes through checkpoint router weights outside timing. CUDA event
samples cover route packing, activation quantization, the two expert projections,
route-weighted SiTU, and the expert sum. Each sample starts with a cold L2 cache.
Repeated replay must preserve outputs and CUDA allocator counters. Add
`--reference PATH` to compare each selected layer and shape with fixtures from
`qualify/inkling2_mini_reference.py`; its `--rows` must include every benchmark
shape. Add `--compile` to compile only the expert operation with Inductor.
The default captures direct Triton launches and PyTorch reductions. Neither mode
measures attention, drafting, complete decoder rounds, or service throughput.
`--autotune-effort` selects b12x tuning during model preparation; Mini's custom
expert Triton configurations require separate measurement and numerical checks.

## Muse Spark Open

The `muse-spark-open-nvfp4` alias selects
[`meta-models/Muse-Spark-Open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4)
at revision `4239e4db19376904f2e82c167e78f70abb5455fe`. Text preparation uses
eight SM120 GPUs, checkpoint NVFP4 experts, FP8 E4M3 KV storage, a 262144-token
context, four concurrent requests, and 4096-token prefill chunks. Target and draft
queries and attention outputs use BF16. Image, audio, and video are not prepared.

DFlash2 drafting uses
[`nvidia/Muse-Spark-Open-816B-A42B-DFlash2`](https://huggingface.co/nvidia/Muse-Spark-Open-816B-A42B-DFlash2)
at revision `fbec887a79866e9ecff6c57adfd9fd02aa3cadea`. Preparation downloads
its configuration and weights into the configured Hugging Face hub cache. The
five-layer BF16 draft uses eight-token blocks with seven proposed tokens, target
features from layers 3, 19, 31, 47, and 59, and 2048-token sliding attention.
Target and draft histories use unit-scale FP8 E4M3 storage. The default adaptive
verification catalog uses width-one and width-eight graphs with per-request
prefixes of one through eight tokens and 32 packed target-token rows.
`--mtp-draft-tokens N` selects zero through seven proposals;
`--no-mtp-adaptive-verification` fixes the verification width. `--no-mtp` skips
the draft download, weights, state, and speculative graphs.

At tensor parallelism eight, draft weights occupy 1,596,065,024 bytes per rank,
including replicated convolution and candidate-selection tensors and fused context
projections. Each continuation row occupies 27,525,120 bytes with draft history
or 24,903,680 bytes with `--no-mtp`; each 128-token paged KV block occupies
524,288 bytes. These cache sizes exclude transient graph scratch.

Sampling follows the checkpoint model card: temperature 1.0, top-p 1.0, and
top-k disabled. The checkpoint generation configuration's top-k 64 is not the
recommended inference default. Reasoning effort accepts `low`, `medium`,
`high`, and `xhigh`, with `xhigh` as the template default. Set
`reasoning_effort` or `chat_template_kwargs.reasoning_effort` explicitly to
override it.

Ignition applies `hyperflare_recipes/recipes/muse_spark/assets/chat_template.patch.json`
to the downloaded checkpoint template. The annotated result preserves the canonical checkpoint bytes when message marks are removed.
Native recipient headers route `self` messages to reasoning, `commentary` and
`user` messages to visible content, and tool recipients through ATEM function
calls. `<|eom|>` separates messages within a generated turn; `<|eot|>` and
`<|end_of_text|>` end generation. Tool arguments in request history are normalized
to JSON objects before rendering. Caller content and header attributes retain
the canonical control-sequence escaping.

```sh
.venv/bin/ignition export muse-spark-open-nvfp4 --gpus 0-7 --prompt-logprobs
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/muse-spark-tp8.safetensors
flare-cli/target/release/flare run /data/flare-runtime/muse-spark-tp8.safetensors --gpus 0,1,2,3,4,5,6,7
```

## Gemma 4

The Gemma 4 recipe prepares text generation on one, two, or four GPUs with a
262144-token context, four concurrent requests, and 4096-token prefill chunks.
The recipe declares no image input. Its aliases select these pinned checkpoints:

| Alias | Checkpoint repository |
|---|---|
| `gemma-4-e2b` | `google/gemma-4-E2B-it` |
| `gemma-4-e4b` | `google/gemma-4-E4B-it` |
| `gemma-4-12b` | `google/gemma-4-12B-it` |
| `gemma-4-26b-a4b` | `google/gemma-4-26B-A4B-it` |
| `gemma-4-31b` | `google/gemma-4-31B-it` |
| `gemma-4-e4b-nvfp4` | `unsloth/gemma-4-E4B-it-NVFP4` |
| `gemma-4-12b-nvfp4` | `unsloth/gemma-4-12b-it-NVFP4` |
| `gemma-4-26b-a4b-nvfp4` | `nvidia/Gemma-4-26B-A4B-NVFP4` |
| `gemma-4-31b-nvfp4` | `nvidia/Gemma-4-31B-IT-NVFP4` |

Speculation defaults to five draft tokens with adaptive rectangular
verification; `--mtp-draft-tokens N` selects zero through seven. The draft is
Google's matching `google/gemma-4-*-it-assistant` checkpoint at a revision pinned
in `hyperflare_recipes/recipes/gemma4/config.py`, downloaded into the Hugging Face hub
cache. A target checkpoint may instead carry the draft in its `assistant/`
directory. `--no-mtp` omits the draft. Sampling defaults are temperature 1.0,
top-p 0.95, and top-k 64.

```sh
.venv/bin/ignition export gemma-4-12b --gpus 0
```

## Storage and graph capacities

Gemma 4 and Muse Spark default to four concurrent requests. Gemma 4's speculative
target-token capacity is the larger of padded concurrency and draft count plus
one, giving six rows at its default settings. Muse Spark declares 32 packed
target-token rows for seven DFlash2 drafts at concurrency four. Other recipes
default to 32 concurrent requests, with speculative recipes declaring 128 target-token rows independently
of concurrency.
Explicit flags and configuration override these defaults; a core's capacities
are fixed at export. Memory planning rejects capacities that do not fit the
selected GPUs.

| Recipe | Draft tokens | Verification layout | Speculative graphs at default concurrency | Maximum drafts at batch 32 |
|---|---:|---|---:|---:|
| Qwen3.8 Flash, GLM 5.3 | 5 | Rectangular | 34 | 3 |
| Step-5 | 3 | Rectangular | 24 | 3 |
| DeepSeek V4, MiniMax M3.1 | 5 | Packed | 64 packed + 6 width-one | Up to 5, sharing 128 rows across requests |
| DeepSeek V4.1, MiMo V2.6 Pro, Kimi K3, Kimi K3.1 Pro, Nemotron Bolt, Qwen3.8 27B | 7 | Packed | 64 packed + 6 width-one | Up to 7, sharing 128 rows across requests |
| Gemma 4 | 5 | Rectangular | 10 at concurrency 4 | Not prepared at default concurrency |
| Muse Spark | 7 | Packed | 49 packed + 3 width-one at concurrency 4 | Not prepared above concurrency 4 |

The 128-row rectangular catalogs cover full draft depth through batch 16.
Gemma 4's six-row default covers five drafts at batch 1 and two at batch 2,
with width-one execution at batch 4. The counts include
width-one speculative graphs and exclude ordinary decode, prefill, maintenance,
and vision graphs. Capturing full rectangular depth at batch 32 requires 192 rows
for five drafts or 256 rows for seven drafts, set with
`--speculative-token-capacity`. Every packed recipe's round graph count is bounded
independently by `--speculative-graph-budget`.

Every model export prints a VRAM inventory for each rank after final publication,
including exports without `--verbose`. Heliopause measures device usage and core
allocator mappings; Ignition attributes retained ranges to checkpoint tensors,
graph temporaries, I/O and persistent state, communication buffers,
kernel globals, and allocator slack. Owner fields and defining source locations
identify the largest consumers in each category. Aliased ranges count once;
shared storage displays representative tensor owners.

Preparation-only storage is separate from fixed core storage. Cache figures
count physically backed pages, not their virtual serving capacity. Mapped host
storage and imported peer mappings are listed outside local VRAM totals. PyTorch
allocated and reserved bytes overlap the attributed storage. Cubin data sizes are
not resident code sizes: graph executable overhead, kernel code, other driver
allocations, and other processes remain in the unattributed device-usage remainder.
The returned `RuntimeCore.memory_inventory` contains every attributed source
group; console output shows the largest five per category. Source locations name
owning classes or closures, not allocation stack traces.

Ignition commands accept `--config PATH`; the default configuration is
`~/.config/flare/config.toml`. Storage locations are configured with
`[paths] hub_cache`, `kernel_cache`, and `core_cache`; `[memory] reserve`
leaves GPU memory available for other processes during preparation and serving.
Ignition additionally budgets 1 GiB for warm-up and capture, plus 128 KiB per
effective prefill token above 4096, including mixed prompt/decode rows.
Preparation KV backing covers a prefill chunk plus boundary pages per captured request row, unless an
explicit preparation page count is supplied programmatically. Continuation
backing covers the null row, live request and verification rows, and snapshot
destinations used during preparation. Planned prefix-cache slots remain virtual;
they do not require physical backing during export. The memory report separates
the declared continuation extent from `preparation_state_rows` and
`preparation_state_bytes` where those extents differ. Both caches retain their
full virtual extents in the core. Helios
sizes its caches after uploading the selected graphs, keeping a separate 64 MiB
driver margin.
At core load time, `flare run --kv-cache-limit context` bounds the shared
KV pool by one prepared context; `concurrency` uses one context per selected
active request, and the default `memory` fills the available budget. Runtime
`--memory-limit` accepts an occupied size (`30G`), free reserve (`-30G`), or
fraction of total device memory (`0.8`). It replaces the exported serving
reserve and includes model resources as well as caches. Both flags apply at
core load time without another export. See
[runtime memory limits](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#runtime-memory-limits) for rounding,
minimum capacities, and integrated-memory accounting. These flags do not
affect preparation's memory policy.

Before compilation and capture, preparation prints a persistent graph catalog
with counts, batch and prefill capacities, logical widths, physical target rows,
and draft depths, including when `--verbose` is omitted.
Ignition captures power-of-two
batch capacities through the concurrency limit
and width one at every bucket. Rectangular speculative and verification shapes
require `batch * width <= speculative_token_capacity`; the preparation flag
`--speculative-token-capacity` defaults to 128 physical target rows except for
Gemma 4's derived capacity and Muse Spark's 32 rows. Packed recipes use the
shared capacity selection
described under DeepSeek V4.1 rather than rectangular `batch * width` shapes.
Flare can reduce concurrency at load time. Rectangular catalogs permit smaller
positive draft limits; packed catalogs require their captured positive depth or
zero. Prefill capacity stays prepared.
With `--mixed-prefill`, Qwen also captures mixed prompt/decode graphs: every
prompt bucket at width one and one balanced prompt bucket at each wider
verification depth, for each batch capacity of at least two. The ordinary and
draft-state-maintaining catalogs remain distinct. Mixed capture is disabled by
default and independent of the MTP flags.
See [mixed graph coverage](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/scheduling-runtime-design.md).

## Serving runtime cores

Load an exported `.safetensors` core directly with the native CLI:

```sh
./flare-cli/target/release/flare run /data/flare-runtime/qwen38-tp2-mtp5.safetensors \
  --gpus 0,1
curl --fail http://127.0.0.1:8000/health
```

Select a subset of a core's captured execution capacities:

```sh
./flare-cli/target/release/flare run /data/flare-runtime/qwen38-tp1-mtp5.safetensors \
  --gpus 2 --max-concurrency 2 --mtp-draft-tokens 3 \
  --no-mtp-adaptive-verification
```

`--mtp-draft-tokens N` limits each round to N drafts plus its pending input.
`--mtp-draft-tokens 0` selects ordinary prefill, decode, and prefix-cache graphs
without draft execution or draft-state updates. Speculative exports contain
these ordinary graphs by default. Ignition's `--mtp-only` omits their construction,
tuning, compilation, and capture, reducing preparation resources and core graph
count. It requires positive draft depth and rejects `--no-mtp`; cores exported
with it reject native `--mtp-draft-tokens 0`. Adaptive width-one rounds retain draft state so
later rounds can resume speculation. Ignition's `--no-mtp` excludes the draft model
during preparation. `--mtp-adaptive-verification` selects among the loaded
widths; `--no-mtp-adaptive-verification` selects the fixed width where captured,
with width-one execution available at larger batch capacities. Omitted flags
use the core's serving defaults. Limits cannot exceed captured capacity;
missing required batch/width combinations fail before GPU initialization.
Concurrency three requires the batch-four bucket. Only selected graphs and
required kernel functions are loaded. Weights, MTP weights, and transport buffers
retain their prepared layouts. Continuation rows and KV pages occupy separate
fixed virtual ranges with declared maximum extents. Helios backs those ranges
according to selected concurrency, verification width, and available GPU memory;
reducing execution state leaves more physical memory for KV pages.

The selected GPU count must match the core, and each GPU must match its
rank's architecture and memory requirements. Flare serves all ranks in one
process with one execution thread per rank. Its dashboard runs on an
interactive terminal. Use `--api-key-file PATH` to supply a serving API key;
exported cores do not contain the key. Stop Flare with Ctrl-C or SIGTERM
so native replay drains before CUDA resources are released.

## DGX Spark

DGX Spark's GB10 is SM121 and shares physical DRAM with the CPU. Prepare an
SM121 core on Spark; an SM120 core does not satisfy the architecture
check. GPU weights, KV, registered host buffers, resident embedding tables,
compiler workers, and the OS compete for that memory. Set `[memory] reserve`
for host activity as well as driver headroom; `reserve = "4G"` leaves four GiB
outside the model's cache budget. RAM embedding tables load before cache
sizing. Disk embedding tables use bounded staging and can retain their scale
planes in RAM with `--embedding-table-resident-scales`. The loader accounts for
resident scales and the optional row cache before sizing KV, for both PLE and
Engram cores. Disk tables default to a 1 GiB host-RAM row cache per Spark;
`--embedding-table-cache-size` overrides it, and `0` disables it.

Spark's NVML interface does not report VRAM capacity. Ignition identifies an
integrated device through CUDA and uses Linux `MemAvailable`, capped by CUDA's
device total, for planning. Qwen preparation and Helios use the same available
RAM budget when allocating weights and caches; swap is not GPU capacity.
CUDA free-memory queries exclude reclaimable page cache on GB10. Compiler worker
budgets account for both CPU and GPU allocations in shared RAM. Helios sizes
its caches independently after loading.
VMM allocations and registered host mappings remain distinct CUDA
memory types despite sharing DRAM; do not dereference a device allocation on
the CPU or replace system-scope synchronization with volatile accesses. See
[NVIDIA's Spark CUDA guidance](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html).

A model too large for one Spark runs tensor-parallel across two, three, or four Sparks,
one rank per host, reducing through b12x RoCEnante over their ConnectX-7 ports:
`ignition export --ranks N --rendezvous ADDR:PORT` on rank zero with
`ignition join` on each peer writes one core on rank zero, and
`flare orbit run NODE:CORE --cluster NAME` serves it from any machine,
starting every rank through its host's `flare agent`. See
[serving across DGX Sparks](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for agent installation, pairing,
and failures.

## Core and development serving

Export a core, then launch the native server:

```sh
.venv/bin/ignition export qwen3.8-flash --gpus 0,1
.venv/bin/ignition convert CACHE_ENTRY --form packed --output qwen.safetensors
flare-cli/target/release/flare run qwen.safetensors --gpus 0,1
```

To test a serving-only Rust change, rebuild Flare and load an existing compatible
core. Re-export when changing prepared kernels, capacities, or the core
format. Export publishes a cache entry and takes no destination;
`ignition convert --output` destinations must not already exist.

Use `.venv/bin/ignition export --help` for preparation flags and
`flare-cli/target/release/flare run --help` for serving flags. See [the runtime core design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/runtime-core-design.md)
for resource ownership and [the CLI design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md) for configuration.

For fault diagnosis, `ignition debug-serve` hands prepared graphs directly to
Helios without exporting a core. Its native path requires Heliopause's
`qualification` Cargo feature. All debug modes, including `--direct` and
`--eager`, are unsuitable for actual serving or apples-to-apples performance
comparisons against other runtimes; use an exported core with `flare run`.
Select idle devices explicitly; see [the debug launch example](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#development-without-core-export)
for the extension build and diagnostic commands.


# Source: runtime-core-design.md

# Runtime cores: the preparation boundary and native serving

Flare serves a prepared model from a runtime core containing everything a Rust
process needs to rebuild the model's CUDA graphs and storage without a Python
interpreter. The [core format](core-format-design.md) defines a packed
`.safetensors` file and a directory form with `model.safetensors` plus immutable
payload companions. The Flare model cache stores the directory form. Engine upgrades preserve previously supported models without re-export.
Execution ABI labels do not gate loading; declared operations and layouts are validated. Preparation happens in Python with PyTorch, Transformers, and b12x. Serving requires the NVIDIA driver,
the core, the Rust `flare` executable, and its system library dependencies:
the C and C++ runtime libraries, plus libibverbs on aarch64 Linux builds, which
enable RoCE. libjpeg-turbo is compiled from source through the `turbojpeg`
crate's `cmake` feature; the x86-64 Linux executable has no dynamic
libturbojpeg dependency. Python and preparation tools are not required.
The [core design](core-design.md) defines the model contracts, scheduling,
and cache behavior that the served process implements; this document defines
how the prepared state leaves the Python process and how it is reconstructed.

## 1. Components

![Flare component relationships](images/component-architecture.png)

| Component | Role | Implementation |
|---|---|---|
| ignition | Internal preparation command: plans, exports, and prepares cached cores for native serving | The Python command line under `ignition/cli/` |
| heliopause | CPython extension imported by Ignition. It owns preparation storage, export recording, graph serialization, payload transfer, and signed core publication | The `heliopause/` Rust crate; Python distribution `flare-heliopause`, import `flare_heliopause` |
| Helios | Rust runtime library. It rebuilds a core into a live CUDA context and serves it | The `helios/` crate, including `src/runtime_core/` and the server |
| flare | Shared application library for acquisition, publisher trust, core loading, and serving sessions | The `flare/` Rust crate |
| flare-cli | Public serving command. It uses Flare and Helios to load a core and run the terminal server | The `flare-cli/` Rust crate; section 5 |
| flare-winui | Native Windows desktop client using the shared application library through a C binding | C++/WinRT shell and Rust bridge under `flare-winui/` |

Preparation knowledge, recipes, planning, checkpoint acquisition, the kernel cache,
compilation, kernel optimization, and capture stay on the preparation host.
Prepared tuning graphs can select persistent runtime binding values during
native startup. Their candidate kernels, launch geometry, fixtures, and scratch
are already compiled and captured in the core. Ignition imports
`flare_heliopause` and passes graph handles, allocation declarations, tensor-view
metadata, and resource owners through `ignition/preparation/runtime_core.py`.
The Rust exporter in `heliopause/src/export/` reads the graph and storage,
records the core resources, and publishes the files while releasing the GIL.
`ignition export` writes the core, closes the
prepared model, and exits. `flare run CORE` loads it in a separate Rust
process. Graph handles and Python resource owners do not cross the process boundary. Helios has no CPython dependency;
heliopause owns the CPython hooks and preparation allocator and uses Helios's
CUDA interfaces. Heliopause has no executable or embedded interpreter. `flare` and Helios are
the public deployment surface. Ignition and heliopause are internal preparation
tools. Dependency direction is `flare → Helios` and `heliopause → Helios`;
Helios has no dependency on either preparation tool.

### Distribution builds

From the repository root, build public executables with:

```sh
cargo build --locked --release --manifest-path flare-cli/Cargo.toml
```

The executable is `flare-cli/target/release/flare` (`flare.exe` on Windows). Docker and
native-serving CI use this build. The release profile strips symbols and retains
Rust panic messages, source locations, and unwinding behavior. Builds use the
stable toolchain without unstable compiler flags. Source paths, required dynamic
imports, API routes, metrics, and operational errors remain observable. Publisher
stamping through `python -m ignition.release` preserves the embedded
verification-profile section.

## 2. The preparation boundary

Ignition records the inputs this section describes while preparing a model, and
refuses to write a core when any of them is incomplete.

Ignition supplies captured graph handles, allocation and cache declarations,
tensor shapes, strides and numeric roles, compiler parameter signatures,
frontend metadata, and resource owners. File-backed embedding tables supply
checkpoint ranges; generated tokenizer and template assets supply text.
Heliopause owns CUPTI callbacks, graph introspection, pointer reachability,
device-to-host transfers, graph and core serialization, asset materialization,
cubin debug stripping, hashing, compression, signing, conversion, rank payload channels,
and publication. Ordinary export retains each captured CUDA template and an
instantiated executable, together with its external CUDA pool and kernel owners.
This keeps one executable per exported graph resident during preparation.
Native export copies graph nodes, argument bytes, attributes, and annotated edges;
it performs function discovery, allocation binding, relocation checks, and
serialization while those resources remain alive. The Python executable is not
stored in the core: Helios reconstructs and instantiates graphs when loading it.
Diagnostic captures can also record metadata through post-instantiation hooks
before releasing their templates. Export retains graph resources, copied metadata,
storage, contexts, pool owners, and kernel owners until native CUDA work has drained.
A failed drain retains those
owners. Final assembly consumes rank indexes and open source file ranges
independently of the prepared model.

**Storage.** PyTorch's persistent device allocations come from one address range
reserved before model loading: 1 TiB per rank from `0x0800_0000_0000` on Linux or
`0x0400_0000_0000` on Windows, backed on
demand with `cuMemCreate` and `cuMemMap` at allocation granularity. Cores
reserve GiB-aligned ranges covering stored allocations and the declared maximum
extents of dynamic caches; unused gaps in the preparation arena are omitted. PyTorch
allocates through a `MemPool` whose pluggable allocator is the Rust arena in
`heliopause/src/allocator.rs`, so weights, state, pages, and the
graph pool all live inside the range. Ordinary preparation and capture use
separate PyTorch pools backed by that arena. Mapped host buffers, including
n-gram request mailboxes, use fixed addresses from `0x0c00_0000_0000` when
the device rank ranges fit below it. Larger Linux layouts start host storage
at `0x2000_0000_0000` to avoid overlap. Each rank has a disjoint 1 TiB host
range; the native allocator reports the selected base to Ignition.
Linux maps and registers host pages; Windows uses host-backed CUDA VMM.
Both expose the recorded address to the CPU and GPU. A CUPTI subscriber logs
driver allocations and removes records when their context is destroyed.
Persistent device allocations outside the arena are grouped into complete
VMM pages and placed within reservations aligned to the device's allocation
granularity. Reservations without retained allocations are omitted. Only their
live byte spans are considered for payload storage; page gaps are zero. Before
copying, the exporter checks that each external allocation belongs to the
serving context. On Linux integrated GPUs, preparation reserves the low address
window through 256 GiB without physical backing. Windows retains the driver's
low allocation pool. Export on either integrated platform rejects reachable
external device storage below 256 GiB, where context mappings can prevent replay.

The model exporter retains allocations reachable from graph arguments, copy
and memset endpoints, module globals, native execution buffers, and declared
peer storage. It follows pointer-bearing allocation contents while writing
tensor payloads. Checkpoint transfers record numeric tensor spans with weak
storage ownership; expired or resized storage cannot reuse those declarations.
Live floating-point tensor views supply additional numeric spans, excluding
integer aliases and holes in strided layouts. Native input/output buffers are
numeric by their execution contract. These spans are leaves in the traversal:
their storage is retained when referenced, but their values are not interpreted
as addresses.

Numeric-span discovery merges overlapping allocation coverage, excludes
zero-initialized storage, and deduplicates identical live tensor views. Integer
aliases crossing coverage boundaries suppress floating-view inference in
their covered bytes. Strided layouts
retain their holes; fragmented persistent views without bounded span metadata
remain conservative rather than expanding an unbounded interval catalog.

Preparation uses temporary PyTorch pools backed by the core allocator during
loading and tuning. Retiring a pool releases whole free segments before forward compilation;
live tensors retain their storage and addresses. Address candidates within those
pools must fall within requested allocation sizes, including in retired pools
with surviving tensors. Inactive blocks and the padding between a live block's
requested size and its allocator-rounded size are cleared and excluded from
payload reads. Their stale contents cannot retain other allocations, and stale
address candidates cannot retain those unused bytes' backing segments. This
filter excludes the private graph pool: its intermediates remain live through
captured replay even when their Python tensors have been released. Explicit
resource bindings retain their allocations independently of candidate scanning.

Compiler-declared scalar arguments are also leaves. Triton signatures are
checked against the driver's parameter sizes; kernels with integer-to-pointer
conversions, inline assembly, or opaque calls retain conservative argument
scanning. Untyped structs, tensor maps, globals, and integer/byte storage without
a numeric role are scanned for address candidates. This can retain false
positives and retains complete backing segments, including unused bytes within
a reachable segment. The preparation metadata does not enter the serving index.
Omitted arena allocations keep their virtual ranges reserved and physically unmapped,
so an unexpected access faults instead of reaching another allocation.

Before export, model recipes declare disposable KV and scratch storage,
including target and MTP page pools, operator workspaces, decoder and vision
intermediates, and sampling and verification temporaries. The graph memory
pool holds only graph-local intermediates and is also cleared, as are unused
bytes in the preparation allocator. Weight tensors, MTP weights, rotary
tables, pointer tables, and required initialized metadata retain their contents.

Serving accepts payload format 2 and signed format-4 and format-6 logical-resource
containers, with structural contract validation in every carrier. Execution ABI numbers
do not gate loading. Engine upgrades must preserve previously supported models. Unsigned rank staging cannot load.
The canonical format uses signed content IDs, payload-relative initializers,
and unsigned physical locations; see [payload cores](core-format-design.md).

`ModelIndex.contract`, stored as `DeploymentBody.contract` in a payload core, is
a typed `ServingContract`. It declares serving defaults
and a versioned `ModelContract` containing vocabulary bounds, vision capacities,
attention-history storage, page-table views, graph value sources and dependencies,
completion cursors, and frontend syntax. `ModelIndex` field 4 is reserved; arbitrary Protobuf
`Struct` configuration is not accepted. Execution ABI 6, model contract 3, and
payload format 2 are the versions Ignition writes; they are independent version
domains. Helios loads model contract versions 1 through 3 and rejects others.

Two prepared-contract fields fail validation when absent or out of
range. `vision` (Protobuf message `VisionCapacity`, Rust type
`VisionCapabilities`) must decode to a well-formed value: a
text-only core encodes the explicit all-zero value (`feature_slots`,
`features_per_request`, `max_images`, `patches_per_feature`, and
`patch_features` of 0 with empty `patch_capacities`), and an absent or null
`vision` fails the contract decode (a null submessage raises
`invalid type: null, expected struct VisionCapabilities`). For vision cores
using `ImageLayoutKind::Bracketed`, `patch_features` declares the per-patch
float width of `vision_pixel_values` (for example `768` for 16×16 RGB Gemma 4
patches); `0` defaults to the legacy temporal-merge width (`1176`) for existing
cores. At server bootstrap, Helios also verifies that the loaded image
processor's patch width, `patches_per_feature`, per-image patch budget, and
maximum bracketed envelope span agree with the prepared contract and
`prefill_chunk_size`. Every graph contract also carries
`embedding_tables`, whose entries index the core's embedding-table
catalog and are validated against the catalog size at core
validation: a core that ships no embedding-table resources must
give every graph an empty `embedding_tables`, and any entry outside
the catalog fails with `graph requires an absent embedding-table
resource`.


Semantic bindings name a destination buffer and an enum-selected value source.
Indexing distinguishes scalar, submission row, active row, physical request row,
and packed-token storage. Offsets and padding are explicit. Omitted transfers
retain device bytes. Persistent state views contain byte offsets, strides, and
extents within declared buffers; graph state accesses describe reads and writes.
Paged key/value and latent histories refer to actual cache planes. Continuation
rows hold recurrent state, sliding windows, partial pages, and other captured
model histories. Shared cache allocation sizes the physical backing independently
of model identity. Native code implements no attention state-update computation.

Frontend enums independently select tool/reasoning parsers and image preparation
and layouts. Marker strings, feature tokens, and atomic
image spans are data. Enum zero and unknown identifiers are rejected; enum
numbers are stable and removed values must be reserved. Frontend identifiers
cannot select scheduler, cache, text-graph packing, or completion policy.
Message checkpoints derive from exact rendered prefixes without role filters.

The index stores complete recipe-declared sampling parameters in
`DefaultSamplingParameters` and structural frontend settings in
`FrontendSettings`. Sampling defaults are manually verified against model-card
recommendations for the default serving mode; checkpoint configuration does not
select sampling policy. Missing values reject loading rather than inheriting
another model's settings. `DefaultSamplingParameters.ranges` contains optional
inclusive `min` and `max` bounds for temperature, top-p, top-k, min-p, and the
repetition, presence, and frequency penalties. Each supplied range must contain
its declared default, and both endpoints must be valid sampler values. Numeric
request values are clamped to these bounds; omitted ranges fix parameters at
their defaults. Cores without range fields use this fixed-default policy. Seed
remains request-controlled.

`FrontendSettings` contains EOS token IDs, the special-token strings used by the
chat template, and optional image settings. Qwen image settings contain resize
area limits, learned-position geometry, and image/video token IDs. MiMo image
settings contain resize limits and channel normalization. DeepSeek's image profile
has fixed geometry validated by Ignition. Gemma 4 image settings contain patch
and pooling geometry, the soft-token budget, and the validated envelope token
strings (`image_token`, `start_token`, `end_token`). Preparation reads and validates structural
checkpoint config files, then exports only these consumed fields. The only frontend
payload assets are `tokenizer.json` and the Jinja chat template; raw generation,
tokenizer, processor, and model configuration files are not included.

Payload descriptors bind destination ranges to signed content objects. Unsigned
locations supply physical placement. Payload aggregation and initializers are
defined in [payload cores](core-format-design.md). The metadata declares
rank bundles, peer-memory ownership, serving configuration, frontend assets,
allocations, kernels, and graph programs for each prepared deployment.

Graph bodies, cubins, module globals, packed tensor data, tokenizer data, and
other frontend assets live in separate indexed payload spans. A decoded graph body contains its declared number of nodes followed by its
edges. Each record is a little-endian u32 length followed by one Protobuf
`Node` or `Edge`, with a 1 MiB record limit. Kernel arguments, node attributes,
and edge data are Protobuf byte strings. Graph bodies are independent; the
loader need not read an unselected graph to locate or select another graph.
Rust bindings are generated by `prost-build`; Ignition uses checked-in Python
bindings generated by `protoc` from the same schema.

Allocation extents are separate from stored payloads. Each allocation has
ordered, disjoint `data_spans` containing destination byte offsets and lengths.
These are memory destinations and must leave `filename` empty.
Its payload concatenates those spans without padding. Declared disposable
ranges are excluded before device reads; remaining ranges are checked for
zero-filled 64 KiB blocks, which are also omitted. An entirely zero allocation
has an empty span list and no payload. Helios zeroes omitted regions and
copies only the stored spans to their declared offsets. Runtime-sized row and
KV allocations carry no tensor payload. The loader accepts the indexed file
format; incompatible cores must be exported again with Ignition.

Each preparation rank writes its resource file before the model file is
assembled. After all ranks finish exporting and peer ownership is recorded,
Ignition leases the payloads referenced by the rank files. In a single-host
tensor-parallel export, the supervisor monitors peer liveness while the ranks
close their prepared models. Each peer also releases its registered host buffers
and acknowledges completion. Rank zero then starts the 60-second deadline for
Gloo shutdown and peer exit. It joins the peers and releases its host buffers
before assembly. Final file assembly requires only rank files and their indexes.
N-gram table payloads are appended directly from checkpoint
file ranges during rank export, without materializing their contents in
preparation memory.

### Checkpoint codec layout

The optional `CacheContract.codec_layout` (`CodecLayout`) declares lossless
storage formats that Selene may use for cache write-back and restore across
memory, local disk, and pool tiers.
Cores without this field serve with compression off. Requesting compression
requires a supported layout.

The optional `CodecLayout.gpu_module` names a compiled cubin module stored in
each rank's `modules` table for GPU checkpoint compression. Helios skips loading
this module when `--lossless-kv-compression` is `off` or `cpu`, and loads it
lazily when `--lossless-kv-compression gpu` is requested. Cores exported without
`gpu_module` continue to serve with `off` and `cpu`.

A unit is one rank's share of a logical cache page or one continuation row.
Each field names an execution buffer, a byte offset and length within its
unit, and a storage encoding. Revision 1 field encodings and block sizes are
specified in [`selene-manager/PROTOCOL.md`](../selene-manager/PROTOCOL.md#lossless-packet-format).

### Native export transfers and progress

The exporter in `heliopause/src/export/` performs bulk I/O while the GIL is
released. CUDA downloads and storage commits each use a two-slot pinned ring
with 8 MiB per slot, reserving 32 MiB per preparation rank.
File transfer workers share bounded pools of 8 MiB buffers with 4 KiB alignment
padding, including a reserved scratch pool for unaligned source ranges.
Transfer concurrency uses the smaller of 1 GiB and one sixteenth of available
host RAM, divided across preparation ranks after accounting for capture's pinned
rings. Every rank retains at least one lazily allocated file buffer even when
this estimate cannot cover the minimum storage. Low available RAM reduces
concurrency; allocation and I/O failures propagate normally. Capture releases its
storage-transfer pool and pinned rings before materializing frontend assets.
Publication after model closure uses the full file-transfer budget. Concurrent
preparation and rank-transfer processes budget their pools independently.
Metadata and cubin images occupy separate retained storage.

Rank transfers borrow established control and fabric sockets. The binding retains
their Python owners until all native workers have joined, including cancellation
and error paths. Callers lend these sockets exclusively: they must not close them
or perform other reads and writes until the transfer returns. Native export
returns authenticated channel sequence counters for Python to restore before
resuming use.

Linux bulk reads and writes use `O_DIRECT` with `io_uring`; Windows uses
unbuffered overlapped I/O. Aligned bulk transfers bypass the filesystem page
cache. Unaligned source ranges use aligned scratch reads, and small headers,
leading bytes, and trailing bytes use positioned I/O where needed. Output files
retain their exact declared lengths. Direct-I/O errors fail the operation.

Payload publication verifies source bytes and existing cache objects before reuse.
Cache publication checks up to eight payloads concurrently, retaining each
verified object's file handle and cache lease until its staging link is created.
Object installation, staging links, and location records remain serialized.
Every duplicate source occurrence is verified; authorized cached-weight reuse
applies its own pinned-object checks.
A cache miss installs an immutable object without replacing existing entries.
`--no-weights` requires exact cached weight payloads, including tuned weights;
missing or corrupt required payloads fail publication. Executable and initial-state
payloads may be installed during this export.

Native stderr rows omit the Flare banner. Rank-zero capture reports storage
clearing, graph inspection and serialization, module/global capture, storage scans,
weight materialization, and frontend assets. Coordinators report export peer waits,
rank transfers, and preparation-resource release before publication.
Publication reports payload assembly, validation, frontend verification, each rank's
executable compression and installation, each rank's data verification and
installation, shared data, metadata signing, and final core commit. Combining
several source deployments first reports source payload verification.

Native phases animate and update elapsed time independently of Python. Byte totals
count plaintext executable inputs or data source occurrences, including duplicate
payloads verified before reuse; they do not claim physical disk throughput or
cache bytes written. Ignition prints one final export success or failure result
with the total elapsed time.

### File placement and addressing

Payload cores use signed content IDs and unsigned locations. Signed format-6
logical-resource containers use the archive reader and structural contract
validation. Payload conversion accepts only payload
cores; converting logical-resource containers requires re-export with Ignition.

Canonical payload cores do not use logical filenames, layout segments, or
key-free conversion of signed logical ranges: they use signed content ids,
payload-relative initializer slices, and unsigned `LocationSet` entries, with
a signing key required only when payload partitioning or signed semantics
change: `ignition sign` and `ignition combine` sign with a publisher key, and
`ignition edit` signs its output with the development key.
See [payload cores](core-format-design.md) for the present-state rules on
canonical forms, packing, publication, locations, and conversion.

### Preparation metadata

Exports through `ignition export` record `PreparationManifest`. Export
staging carries it as `ModelIndex.preparation` (field 12), and the published
payload core signs it as `DeploymentBody.preparation` (field 10).
`PreparationManifest` fixes only the core provenance fields (`version`,
`recipe`, `source_identity`, `checkpoint_repository`, `checkpoint_revision`,
`local_checkpoint`, and canonical `ignition export` arguments in
`reproduction_args` without host-local paths or secrets) and stores all
Ignition-owned preparation options in `repeated PreparationParameter` entries
ordered strictly by unique key. Adding or removing an Ignition-only option
requires no changes to `runtime_core.proto`, `core.proto`, or Helios. A local
checkpoint override is marked explicitly and carries no asserted upstream
revision.

Each `PreparationParameter` pairs a key and typed `PreparationValue` (boolean,
signed or unsigned 64-bit integer, finite 64-bit float, string, or nested list)
with a `PreparationParameterScope` that tells Rust how to compare preparation
compatibility without embedding Ignition option names or default-inheritance
rules:

- `PREPARATION_PARAMETER_SCOPE_DEPLOYMENT`: deployment-local preparation
  options (capacities, compiler, transport, tuning, and speculative shape
  settings). Retained for inspection and reproduction; ignored by core
  combination and cached-weight reuse.
- `PREPARATION_PARAMETER_SCOPE_COMBINE`: shared preparation semantics (such as
  `language_model_only`, `mla_compute_mode`, and
  `speculation.vocabulary_parallel_sampling`) that must agree across combined
  deployments without constraining target-only cached-weight reuse.
- `PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT`: target-model weight conversion
  and packing semantics (such as `online_mxfp8`, resolved `online_mxfp8_scope`,
  and `expert_scale_compression`) that must agree for both core combination and
  cached-weight reuse.
- `PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT`: draft-model weight semantics
  (`speculation.has_draft`, resolved `speculation.draft_body_quantization`,
  `speculation.draft_head_quantization`, and
  `speculation.markov_head_quantization`) that must agree for core combination
  and for cached-weight reuse when the export prepares a draft model. With
  `--reuse-weights --no-mtp`, the export omits draft-weight parameters and
  reuses target views independently of cached draft settings.

Ignition resolves effective defaults and inheritance before export—including
explicitly recording `online_mxfp8_scope` (`all` when omitted) and DFlash2's
effective `speculation.draft_body_quantization` (`mxfp8` when `online_mxfp8` is
enabled with `all` scope)—so core combination and cached-weight reuse perform
generic scope equality checks. Packed speculative preparation still requires an
explicit positive `speculation.graph_budget`.

`RebuildManifest` and `RebuildSpeculation` (`ModelIndex.rebuild` field 11 and
`DeploymentBody.rebuild` field 6) are deprecated and retained only for loading,
inspecting, combining, and reusing weights from cores exported with that
schema. During core combination and cached-weight reuse, Helios projects a
deprecated `RebuildManifest` into the equivalent scoped `PreparationManifest`
view (applying the empty-scope-to-`all` and DFlash2 inheritance rules) so
cores carrying `RebuildManifest` remain compatible with cores carrying
`PreparationManifest` without rewriting stored metadata or weight bytes. A
deployment carrying both `preparation` and `rebuild` is rejected.

Each recipe also supplies its named weight owners. After reachability pruning,
the exporter records retained tensor views in `BundleIndex.rebuild_weights`:
owner paths, packing-owner types, dtypes, shapes, element strides, and
allocation-relative byte offsets. The containing bundle identifies the rank.
Publication converts each rank's catalog into the `PreparedWeightCatalog` of
its `RankBody`, whose views reference allocations by index; allocation
initializers locate those bytes in payloads, and conversion between container
forms preserves the references. Aliased views
share storage. Ignition describes live tensor metadata; Heliopause resolves its
addresses against retained allocations and creates no weight copy.
Meta tensors, discarded storage, and disposable scratch are listed as
unavailable rather than treated as recoverable weights.

Payload rank bodies retain these catalogs inline or in a lossless zstd frame.
Verification authenticates rank metadata and checks decoded size bounds before
catalog consumers decompress one catalog at a time. The catalog contents and
weight reuse comparisons are independent of that encoding.

These catalogs describe prepared storage, whose names and packing can differ
from the original checkpoint. They do not serialize Python objects or execute
imports. A core-based graph rebuild requires a compatible recipe
importer that validates the catalog and supplies any unavailable inputs.
Designed, not implemented: that importer and a core rebuild command.
`--no-weights` prepares from the source checkpoint and reuses cached
payloads. Offloaded embedding planes are described by their typed table
metadata.

`flare inspect --json` reports `PreparationManifest` as `preparation` (with
human-readable scope names and native JSON parameter values) and deprecated
`RebuildManifest` as `rebuild`, leaving whichever is absent as null. Human-readable
`flare inspect` renders `reproduction_args` from `preparation` when present,
falling back to `rebuild` for legacy cores. For logical-resource cores,
per-rank tensor counts appear under `rebuild_weights` (`--all` includes the
tensor catalogs). For payload cores `preparation` and `rebuild` come from the
selected deployment's `DeploymentBody`, read after the signatures verify, or
from the bounded primary-file metadata with `--unverified`. With `--unverified`
they are null when no single deployment is selected, and each `deployments[]`
entry carries its own `preparation` and `rebuild`. `rebuild_weights` is null
for payload cores.
Helios ignores preparation and rebuild metadata during loading and replay,
including unfamiliar versions and scopes. Serving validates the execution
layout and prepared model contract independently. Changing signed preparation
metadata requires signing the core again.

### Publisher authentication and executable access

A payload core, the format `ignition export` publishes, signs its `CoreBody`,
each `DeploymentBody`, and each `RankBody` with Ed25519, and parent bodies
commit to their children by digest;
[payload cores](core-format-design.md#semantic-records) specifies that envelope
(`ProtectedCore`). A signed logical-resource container (`ProtectedIndex`,
formats 4 and 6) carries three ordered Ed25519 signature groups for what
every rank shares, and one signed `RankProtection` per rank for that rank's
resources:

| Group | Authenticated contents | Payload checks |
|---|---|---|
| 1 | Model index without rank bundles, publisher namespace, source URL, development marker, model license name and link when recorded, rank count, and SHA-256 commitments to groups 2–3 | Before publisher acceptance or CUDA initialization |
| 2 | Frontend asset spans and hashes | Before those contents are consumed |
| 3 | Ranges and SHA-256 of shared embedding tables, including padding | With `flare run --verify-weights` |
| Rank *r* | Rank *r*'s bundle; its cubin and graph spans, decoded and stored sizes, and compressed chunk hashes; its module global spans and hashes; and the ranges and SHA-256 of its stored allocations and embedding partitions, including padding | Bundle before loading; resources as for groups 2–3 |

Stored data is ordered by owner: shared tables, then each rank's allocations and table partitions.
Each owner's signed parts describe its contiguous ranges across files. Every signature
of the ranks a process serves is mandatory even when the stored-data scan is
omitted. A process verifies every rank, except a host serving one rank of a
multi-host core, which verifies the shared groups and its own rank only, so
a copy holding only that rank's bytes verifies completely and other ranks'
bytes or signatures do not affect it. Peer transfer sends ranges separately for
each logical file for `format: flare` cores, including headers and signed
padding. Snapshot transfer sends the complete metadata primary and only the whole
blobs selected for a rank. The agent stores core files in a directory per core
and rank. Content-addressed files are hash-verified on arrival and hardlinked
from the agent blob cache, which survives core-directory eviction. Agents and
controllers must speak the same agent protocol version (`PROTOCOL_VERSION` in
`flare-cli/src/orbit/mod.rs`, 6); the HELLO exchange rejects any other version
before files are sent.
Resource classification follows actual consumers in the signed index. Missing,
overlapping, unclassified, or incorrectly classified spans fail loading. The
128 MiB metadata limit applies to the complete signed envelope and to each reconstructed rank body.
The verifier accepts up to 1 GiB of reconstructed metadata across the selected ranks and checks
the aggregate before decoding compressed weight catalogs. The core
contains the signing-key fingerprint, not the verification key. Keys come from
Helios's embedded publisher profiles or explicitly supplied profile files.

The exporter writes each cubin or graph as one zstd frame at level 3.
`ExecutableResource.stored` addresses the frame and `decoded_nbytes` is its
signed decoded length. `chunk_nbytes` is 4 MiB and `chunk_sha256` holds the
SHA-256 of each compressed chunk, with count
`ceil(stored.nbytes / 4 MiB)`. The stored and decoded lengths are each bounded
by 4 TiB. The decoder accepts one bounded zstd frame, caps its window at 8 MiB,
and rejects truncated or extra frames, trailing bytes, and decoded length
mismatch.

For payload format 2 and signed format 6, signatures authenticate the stored frame
and its signed decoded length. Helios authenticates each compressed chunk against
its signed commitment before feeding
it to the decoder; it does not require hashing the entire combined executable
payload first. Acceptance is a trust and license decision: the value passed to
`authorize` equals the signed publisher namespace exactly. It is not key
material. Weights and tables stay uncompressed and retain direct-I/O compatibility
and storage deduplication.

Signed format 4 uses the `flare-package-signature-v4` signature domain and
AES-256-GCM executable encoding. Each encrypted chunk contains up to 4 MiB of plaintext and a 16-byte
authentication tag. The reader validates the signed ciphertext hashes, derives the key
from the publisher key, core ID, accepted namespace, and resource offset, and
authenticates each chunk before exposing its plaintext. Loading these cores
does not modify their signatures, weights, or captured graphs. Signed format 6
uses the domain `flare-package-signature-v6` and payload format 2 uses
`flare-package-signature-v5`. These byte strings are fixed authentication
domains; changing their spelling would invalidate existing signatures.

`CoreClaim::read` returns what a core claims before verification: signer
fingerprint, namespace, official source, and development marker, syntax-checked
so a caller can resolve the signer's identity from them. `VerifiedCore::open`
authenticates the index and publisher binding against the supplied profiles,
for every rank or for one rank of a multi-host core, and exposes the recorded
license. `VerifiedCore::authorize` requires the acceptance string to equal the
signed publisher namespace exactly, records it, and optionally checks the
stored-data contents. Only its `AuthorizedCore` result can enter
`NativeModel::load` or `NativeResources::load`. Executable resources are
hash-checked, decoded according to their signed format, and length-checked before
CUDA receives them. Frontend assets retain signed digest checks. Open core
descriptors remain alive through native
use, including deferred frontend and embedding-table reads; replacing the
pathname cannot redirect those reads. Core files must remain immutable while
loaded. Signatures authenticate bytes and do not sandbox executable code.
Compression does not prevent a user controlling the runtime from recovering code.

Source builds contain no embedded publisher profiles:
`helios/src/runtime_core/publishers.json` is an empty array. Helios reserves an
ELF `.flare_publishers` section for release-provisioned profiles.
Embedded profiles verify signatures when the publisher's repository cannot be
consulted; they confer no verified identity. The private release command stamps
a JSON profile array into a separately named executable:

```sh
.venv/bin/python -m ignition.release flare-cli/target/release/flare \
  --output /path/to/distribution/flare --publishers /private/publishers.json
```

Each profile has `name`, `namespace`, and `public_key` (32 integer bytes), plus
an optional boolean `development`. The public key belongs to the Ed25519 key
used by Ignition. Names in profiles are claims; profile import does not grant
execution trust or verify identity. A key with conflicting profile attributes is
rejected.

Flare establishes identity from the publisher's own repository. On every load
that is not offline it fetches `publisher.json` from the root of the signed
official source on huggingface.co and requires the file to list the signing key
under the core's namespace. A file that omits the key rejects the core
outright, remembered or not, which is how a publisher revokes a key. An absent
file or an unreachable repository leaves the identity unverified unless an
earlier load confirmed it, and loading then needs the key from a profile or
remembered acceptance. Flare displays the publisher,
how its identity was established, the source, the recorded license and its
link, and the full key fingerprint. First use asks for the exact namespace,
which agrees to the license terms at the link, and remembers the key, its
namespace, its verification key, and how its identity was established.
Unattended approval requires both `--dangerously-approve-key FINGERPRINT` and
`--dangerously-accept-publisher NAMESPACE`; both must match even if trust was
previously remembered. Trust never transfers to a replacement key merely
because it uses the same namespace. `flare trust revoke FINGERPRINT` removes
remembered acceptance. Identity rests on control of the Hugging Face namespace,
the same account the model itself is published from.

## 3. Address rules

Parameter bytes are replayed verbatim, so a rebuilt process must reproduce
every recorded address. Three behaviors of the NVIDIA driver, characterized on
driver 610.57.04, constrain how that is done.

- The driver satisfies a `cuMemAddressReserve` request from its current
  64 MiB block whenever the request fits, ignoring the requested address, and
  maps a fresh block at the requested address only when the request does not
  fit. A fixed request of 64 MiB or less can therefore be moved, while a fixed
  request of 128 MiB through 1 TiB is honored at addresses from 8 TiB to
  127 TiB. A core uses large enclosing reservations and maps allocations
  at their recorded offsets inside them; it never relies on small fixed
  reservations. Preparation reserves a 1 TiB arena; runtime cores use
  GiB-aligned enclosing ranges for retained arena storage and external spans.
- Host memory mapped with `MAP_FIXED_NOREPLACE` and registered with the driver
  receives the same device address in every process.
- Tensor-map parameters embed a global address and are 128 opaque bytes;
  module constant and global symbols hold whatever preparation wrote. With
  identical addresses both replay unchanged.

Conditions that break address reproduction fail loudly: the loader compares
the reserved address with the recorded one and the registered host pointer
with the recorded device pointer before it loads any contents.

## 4. Rebuild and serving

`NativeResources::load` in `helios/src/runtime_core/mod.rs` rebuilds a
core in this order: create a context with the recorded flags, limits, and
cache configuration; reserve the recorded range and compare addresses; back
each device allocation at its recorded address and map each host region;
upload contents or zero-fill; apply storage relocations; load modules and
resolve functions, checking each kernel's parameter layout against the
core; set function attributes; add nodes, attributes, and edges; and
instantiate each graph with its recorded flags. The execution manifest is
then rebased onto the live addresses and validated, and the server starts
from this reconstructed contract. `flare run CORE` in
`flare-cli/src/main.rs` starts the shared server directly from the typed contract.

When a single-rank core declares an entry in `Execution.persistent_workers`
(repeated field 8; at most one entry is currently accepted, and multi-rank or
multi-host cluster cores declaring a persistent worker are rejected),
`NativeResources` resolves the CUDA driver Green Context entrypoints optionally
at driver load (failing load explicitly only when a core requires them on an
unsupported driver), retains the device's primary context, partitions device
SMs with `cuDevSmResourceSplit` into two explicit structured SM resource groups
(a worker green context aligned to the device's co-scheduled SM alignment and a
compute green context preserving co-scheduled SM alignment for multi-CTA
cluster launches), applies the core's recorded CUDA context limits and cache
configuration to the primary context and both green contexts, and opens
non-blocking streams for each. All modules, kernels, and graph executables are
loaded, instantiated under their partition's green context (clamping
cooperative grids to that partition's SM count), and uploaded on their
partition's non-blocking stream before the persistent worker starts; the
executor launches the worker graph once on its worker stream only after startup
completes, while compute graphs replay on the compute green context. When the
entry also declares an optional mapped-host `metrics` reference with positive
`metrics_count`, Helios validates that the range is 8-byte aligned and in bounds
for `metrics_count` 64-bit counters and exposes read-only atomic snapshots of
worker state and counter values to Prometheus `/metrics`, `GET /v1/worker`, and
the serving dashboard without synchronizing GPU streams. Shutdown
drains compute and copy streams first, writes `1u32` (release) to the
mapped-host `stop_flag` reference, and polls `cuStreamQuery` on the worker
stream against a bounded drain timeout with context save/restore (returning
`ExecutionError::Drain` and retaining GPU resources on timeout). Resource
teardown stops any still-running worker, synchronizes the primary context,
drains active telemetry counter readers before unmapping allocations, and
only after context synchronization succeeds destroys worker and compute
streams, executables, modules, mappings, green contexts, virtual-address
reservations, and the primary context.

Before CUDA initialization or serving worker threads, Flare restricts
`CUDA_VISIBLE_DEVICES` to `--gpus`, resolving indices within an inherited mask.
When omitted, the list contains the first N visible GPUs for the core's N
local ranks, or one GPU per host for a multi-host core. Core loading finishes
its progress threads before setting visibility. Hub revision detection queries
NVML in a separate process without initializing CUDA.
Rank order follows the selected list; Helios receives contiguous device ordinals
starting at zero, while loading progress retains the CLI's GPU labels. Flare
sets `CUDA_FORCE_PRELOAD_LIBRARIES=0` and `CUDA_DISABLE_JIT=1`. The loader requires
compiled cubins; missing native GPU code fails instead of compiling PTX.

`LoadOptions` selects runtime concurrency, maximum actual MTP draft count, and
adaptive or fixed prefix selection before CUDA initialization. Helios enumerates
available batch capacities directly from the loaded core's execution catalog
within `1..=request_slots` (up to 64) and requires at least one width-one graph
for each required execution kind rather than a hardcoded bucket list. Wider programs fit the
prepared aggregate target envelope. A core must include its configured
maximum prefill chunk; intermediate prefill capacities are optional.

`Execution.completion_token_capacity` (uint32 field 7) declares the maximum
tokens per completion. Zero or omission resolves to eight; positive values are
literal. ABI6 records contain 16 metadata fields followed by that many token
fields. Logprob storage uses the same token capacity. Optional survival storage
uses one fewer position. Proposal-confidence buffers may have one through T−1
positions and must cover every graph’s confidence width, where T is the completion
token capacity. Capacity one omits these zero-depth outputs. All ranks must agree on the resolved capacity. Graph widths
fit this capacity; continuation-state storage has independently declared geometry.

Execution metadata identifies complete speculative programs by B/D/W/P: request
capacity, captured proposal depth, per-request target capacity including the pending
token, and physical aggregate target rows. P is explicit for rectangular programs
as well as ragged programs. D is independent of W and must describe the captured
computation. The loader selects supported reductions from actual programs, rejects
uncaptured capacities, and verifies identical selected catalogs across ranks.
Each program's function dependencies allow kernel selection before graph-body
reads. Graph names do not select semantics.

`QueryLength` inputs bind exact host-selected lengths. `SpeculativePrefixLimit`
inputs bind immutable ceilings and leave actual lengths to a captured GPU causal
allocator. Fixed prefix selection supports host-allocated ragged programs; GPU
allocation requires adaptive selection. A confidence output declares
`confidence_width` and uses FP32 `[2, request_slots, draft_capacity]` frames.

`flare run` accepts `--max-concurrency`, `--mtp-draft-tokens`, and adaptive/fixed
selection flags. Unspecified values retain core defaults. A concurrency limit
of three requires the batch-four bucket. Zero drafts selects ordinary prefill,
decode, mixed, resume, and prefix-cache operations. The optional
`speculation_enabled` field selects complete serving modes for shared operations.
Preparation includes ordinary programs unless `--mtp-only` is selected. Width-one
speculative programs preserve draft context in both catalogs. Selection removes
unused variants before reading graph bodies; captured weights and storage remain
shared. There are no standalone
proposal or verification operations or separate packed-speculative operation.
Helios rejects graph operation identifiers 10, 11, and 13 and the graph kinds
`proposal`, `verification`, and `packed_speculative`. Designed, not
implemented: loading and serving cores that recorded those operations.

Unselected graph templates and executables are never reconstructed. Functions
used only by omitted graphs are dropped, as are unused modules without globals,
except the codec module named by `CodecLayout.gpu_module` while
`--lossless-kv-compression gpu` is active.
Modules with globals retain their persistent contents. Weights, MTP weights,
and fixed scratch remain intact because opaque kernel parameters and persistent
device storage can embed their addresses. `SchedulerLimits.max_active` controls
admission, while `request_slots` preserves the captured physical buffer strides,
and completion-frame extent. The scheduler selects from the
loaded graph catalog instead of deriving a capture budget.

Continuation storage and KV pools use runtime-sized allocation records. Each
record declares its capacity group, bytes per unit, fixed virtual base, alignment,
and maximum units. The core reserves the full virtual extent and stores no
tensor payload or prescribed physical size for these records. Per-rank 1 TiB
reservations place fixed resources in the lower half and runtime-sized regions
in the upper half. Maximum extents are chosen during preparation and validated
for overflow and overlap before loading.

Qwen preparation backs only a prefill chunk plus two pages per captured request
row unless its programmatic configuration supplies an explicit page count.
Forward compilation sees the full virtual tensor shapes. Physical backing is
allocated after compiler workers exit and before warmup and capture; it does
not constrain the serving cache or the checkpoint's context limit.

Shared cache records identify the owning rank, reader ranks, and full virtual
extent. Preparation exports a shareable handle for each physical chunk added
while growing the cache. Helios maps the owning rank's selected physical prefix
and grants every reader access to that prefix; peer records allocate no storage.

Helios maps physical prefixes after loading fixed storage, kernels, and graph
executables and uploading every selected graph. It leaves 64 MiB for driver
bookkeeping, execution streams, and events, plus the core's `reserve_bytes`
when configured. Ignition exports `memory.reserve` as this optional serving
reserve, which defaults to zero; preparation's warm-up and capture headroom does
not reduce the serving budget. All ranks use the same
row and page counts, limited by the rank with the smallest remaining budget.
On integrated GPUs such as GB10, that budget is Linux `MemAvailable`, capped
by CUDA's device total. CPU allocations, registered buffers, and GPU allocations
share physical DRAM; reclaimable page cache contributes to available memory,
while swap does not. Discrete GPUs use CUDA's free device-memory query.
Dedicated rows comprise one null row and the selected request capacity times
the recipe's execution rows per request. KV pages receive the remaining budget,
within their virtual maximum. The planner accounts for mapping alignment and
requires at least 8,192 cached tokens per active request.

The number of physical allocation handles and device mappings is also a driver
resource constraint. Linux UVM duplicates external mappings into a shared RM
client whose automatic handle range is 524,288 entries (`RS_UNIQUE_HANDLE_RANGE`
in NVIDIA drivers
[580.105.08](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.105.08/src/nvidia/inc/libraries/resserv/rs_client.h)
and [615.71.10](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/615.71.10/src/nvidia/generated/g_rs_client_nvoc.h)).
Exhaustion returns `NV_ERR_INSUFFICIENT_RESOURCES`, which CUDA can expose as
`CUDA_ERROR_OUT_OF_MEMORY` despite free framebuffer memory. Combining access
calls alone does not remove the underlying allocation and mapping objects.

The native cache layout reduces those objects without reducing KV pages or
snapshot rows. It first permutes the backing-plane assignment of chunks with
identical bytes per page, byte offset within the plane, and mapped length. Their
row positions and logical page coverage stay the same. It then reorders whole chunks inside an
uninterrupted interval of one snapshot row, merging adjacent spans of the same
KV plane into one backing allocation and one alias mapping. Only complete chunks
wholly contained in one row are reordered or merged. A plane span whose prefix
backs the final snapshot uses two physical handles. The snapshot maps the whole
first handle and the remaining bytes have only their KV mapping.

These transformations preserve every plane's byte coverage, physical byte
count, snapshot address and stride, and the exact set of KV pages conflicting
with each snapshot. The scheduler consumes the same exclusion ranges. Reader
permissions remain allocation-specific. The layout uses ordinary CUDA VMM
allocations at the recorded core addresses and requires no core re-export,
additional framebuffer reserve, allocation retry, or reduced cache capacity.

On a single Linux host, before allocating backing, Helios counts one physical handle for each fixed
allocation or cache chunk and one mapping for each actual device reader of each
virtual address. If the estimated total reaches the NVIDIA GPU kernel Resource
Manager (RM) automatic handle range (`RS_UNIQUE_HANDLE_RANGE`, 524,288 handles
shared across the host's Linux UVM client), the planner
packs the longest contiguous span available in a single plane at each snapshot
address, stopping once the aggregate estimate drops below the limit. A row can
extend toward high page IDs already covered by preceding rows. Each snapshot
retains its admissible low KV prefix, and each prefix of snapshot slots excludes
a subset of its previous pages. Individually retained snapshots can exclude
additional pages when active KV is fragmented.

If those spans still exceed the mapping range, the planner groups KV pages in
successively wider bands derived from CUDA allocation granularity and bytes per
page, stopping as soon as the aggregate fits. It measures each geometry's handle
count before creating any GPU backing and keeps reductions in that count. If
even whole-plane grouping remains at or above the limit, startup fails
explicitly with the handle shortfall before creating GPU allocations. The
scheduler receives the actual intersection of each snapshot with its KV planes
as an enclosing page range. Wider bands can exclude more pages while a snapshot
is retained. Both policies keep the planned number of KV pages, snapshot slots
and physical bytes. The RM estimate covers the model's VMM objects; other driver
objects share the same 524,288-handle range, so deployments near the limit
(such as the 518,232-handle 3,103-page DCP16 layout, leaving 6,056 handles /
1.2%) rely on that remaining headroom.

Multi-host cache agreement exchanges page and row counts. Each host uses the
same canonical layout and includes its snapshot conflict ranges in the
scheduler contract hash. Other operating systems also retain canonical
placement.

Native startup and C1/C4 generation with 32K prefill are qualified for Kimi K3.1
Pro TP16 cores using DCP8 and DCP16 on one Linux configuration (sixteen RTX PRO
6000 Blackwell GPUs with NVIDIA driver 615.71.10), with default memory sizing
and explicit reserves of zero and 1 GiB. Prefix-compacted placements are
qualified on that configuration; wide-group compaction is verified by CPU unit
tests only and has not been mapped through a GPU driver. KV and snapshot
capacities match the physical-memory plan in all six configurations. CPU layout
tests compare every row's exact conflict set and complete byte coverage; GPU
tests preserve snapshot bytes while released KV pages are overwritten. These
checks do not constitute model-quality evaluation.

Immutable snapshot capacity is bounded by borrowable KV backing and the prepared
virtual extent. At load, CUDA virtual mappings expose the same allocation chunks
through the page planes and the snapshot part of the continuation range. Small
interleaved runs of dense page planes keep each snapshot's conflicting page range
close to its byte cost. Planes whose allocation granules span more pages than a
row's byte cost remain dedicated to KV; the densest planes always participate.
Across ranks, the scheduler uses the union of conflicting ranges.
Ranks loaded in separate processes must report identical cache capacities and
snapshot exclusions during the control-channel handshake; a mismatch rejects
startup before replay. Before cache allocation, hosts agree on the smallest row
and page capacities that all ranks can back.
An owned snapshot excludes all conflicting page ids; overlapping exclusions
are reference-counted. A snapshot fitting entirely in execution-allocation
alignment padding excludes no pages. Execution rows never alias KV pages.

Admission reserves the request's KV pages. System, prompt, and terminal snapshots
acquire backing at their capture boundaries, evicting unpinned checkpoints when
needed. If active requests or transfers hold all suitable backing, optional
retention is skipped. An inbound host restore reserves both its row and pages
before transfer. A capacity-blocked restore waits while requests, transfers,
or fenced retirement may release backing and its accumulated wait plus estimated
transfer time remains below half the estimated prefill time it replaces. Wait-budget expiry
permits a recompute attempt even without resource progress. With no remaining
resource holder, admission tries recomputation immediately.
Snapshot and page ownership remain exclusive through graph
and transfer completion, including cancellation and duplicate publication.
Once generation drains, unused output-page reservations are released before
retaining the final checkpoint.

The loader writes the chosen physical row and page counts into `memory_capacity`.
Maintenance kernels consume those device scalars; kernels preserve fixed row
strides and base addresses. Request-to-row bindings separate transport slots
from execution rows. Virtual addresses and all physical mappings are fixed at
load; changing ownership requires no CUDA allocation or remapping. Model recipes declare row
contents and KV geometry; the memory planner does not depend on recurrent or
attention architecture.

The prepared context extent determines page-table shapes and captured workspace
sizes. The runtime sequence limit is the smaller of that extent and loaded KV
capacity after the model's per-request draft-page allowance. Runtime input packing
preserves the prepared strides. A core's prepared ceiling is fixed;
raising that ceiling requires export.

The `flare_snapshot_backing_pages` metric counts page ids excluded by owned
snapshots, including rows awaiting retirement. It counts overlapping exclusions
once. `flare_free_snapshots` counts unowned virtual slots; their backing may be
occupied by KV pages.

The loading display separates allocation capacity from payload bytes.
`Allocate model memory` reports GPU and host capacity. `Load weights` counts
only bytes present in allocation payload spans, including initialized model
metadata, and excludes disposable storage and elided zero blocks.

The loader reads only the bounded index before selection. It decodes selected
graph bodies one record at a time, retains dependency bookkeeping for one
graph, and destroys each CUDA graph template after instantiation and upload.
Cubins are mapped from their file spans while loading; no anonymous copy of
the full kernel catalog is required. Frontend assets are read from their own
file spans. The index and loader metadata are released after startup.

Cooperative kernels use resident worker grids and must tolerate a reduction in
their largest grid dimension, whether X, Y, or Z. If restoring the cooperative
launch attribute returns `CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE`, the loader
queries the kernel's maximum active blocks per SM for its captured block
dimensions and dynamic shared memory.
It multiplies that occupancy by the target device's SM count, reduces the largest
grid dimension to fit while preserving the other two, and retries the attribute
once. A grid that cannot fit by reducing one dimension rejects loading. Fitting
cooperative grids and ordinary launches retain their captured dimensions without
occupancy queries.

The loader releases clean core file pages before CUDA context creation and
after payload loading. On integrated GPUs, distribution and verification can fill
shared DRAM with file cache that the CUDA driver does not count as free memory.
Payload loading opens the core with `O_DIRECT`, bypassing the page cache.
Each rank uses four file-reader threads and four pinned staging buffers of
`4 MiB / rank_count`. Total staging is 16 MiB plus at most one 4 KiB alignment
block per buffer. Reads cover complete 4 KiB blocks; only declared payload
bytes are copied to their destinations. A partial final file block is accepted
when it contains the entire requested payload; missing payload bytes fail loading.
Each rank uploads device chunks asynchronously on its own CUDA stream, with
completion events guarding buffer reuse. Host-resident payloads are copied
from staging into their final mapped allocations. Readers join and uploads
drain before relocations, module loading, or graph execution.

The serving process contains no Python interpreter. Loader tests inspect
`/proc/self/maps` after reconstruction. Startup measurements separate context
creation, address reservation, payload transfer, module loading, graph upload,
and cache allocation.

## 5. The Flare command

Flare resolves its argument to a core, calls the linked Helios library,
supplies the bind address and API key, handles signals, and reports readiness.
Flare owns the terminal banner. Helios supplies loading stages with measured
progress, cycling bars for indeterminate work, results, and elapsed time.
Helios validates the core before reconstruction:
the core's GPU architecture matches the selected device, the recorded
address range is free, free device memory covers the recorded footprint, and
the core's prepared model contract version is one the Helios build
supports (versions 1 through 3). It does not pin a driver version or a Helios build, because sm_120
SASS loads on any driver that supports the architecture and a core stays
valid across Helios builds that keep the contract.

Flare acquires prepared cores from the Hub and resolves offline cores
through the shared model cache. Model recipes, preparation planning, and kernel
preparation belong to Ignition.

## 6. Tensor-parallel ranks as threads

Tensor-parallel serving uses one Rust process with one CUDA execution thread
per rank. Rank
zero's thread also runs the scheduler. In-process channels carry prepared
steps to peer threads; every rank validates the same fence and uploads before
commit. Completion records must agree on request epochs, token consumption,
and status. A 120-second deadline bounds a stranded collective. Shutdown
confirms drain on every rank before releasing any shared storage.

Preparation uses one Python process per rank. Each process reserves every
rank's 1 TiB arena; rank r owns device base `0x0800_0000_0000 + r * 2^40` on
Linux (`0x0400_0000_0000 + r * 2^40` on Windows) and host base
`0x0c00_0000_0000 + r * 2^40`, or `0x2000_0000_0000 + r * 2^40` when the Linux
device ranges extend past `0x0c00_0000_0000`. b12x collective allocations
use the native core allocator. POSIX descriptor passing shares VMM physical
allocations, and importers map each allocation at its owner's recorded address.
Collective signals and generation-tagged payloads are reset after all ranks
drain. Imported mappings are recorded as peer dependencies and stored only in
the owning rank's bundle.

Helios checks that rank allocations do not overlap and creates every device
context before mapping storage. Each mapping receives one `cuMemSetAccess`
grant containing its owner and the ranks whose bundles import that allocation
as peer memory. The signed reader declaration must include these ranks but may
contain unused ranks; cores with all-rank reader declarations therefore retain
compatibility without granting access outside the actual import group. Static
mappings receive access during allocation. Runtime-sized cache mappings receive
access after backing is mapped, before zeroing or graph use. Continuation aliases
have their own access permissions, independent of the KV plane they borrow.

For shared cache allocations, startup logs each reader GPU's `cuMemGetInfo_v2`
free bytes before and after its mapping grants, the signed used-byte delta,
owner, address, backed size, backing mapping count, and reader rank/device pairs.
Physical backing is already allocated at the first sample; no cache backing is
allocated between these samples. These observations include driver access state
and may include other processes' memory activity. They do not measure transient
peaks inside a driver call or establish a safe planning reserve. Remote KV bytes are
not charged as duplicated physical storage. A failed grant reports the exact
mapping range and readers while retaining the CUDA status.

Cache backing and access grants are attempted once. Allocation and access errors
abort startup with their original CUDA status; the loader does not reduce cache
capacity and retry. Capacities are published only after all ranks have mapped
and granted their cache. The fixed model and communication buffers are allocated
before cache sizing. Access to the runtime-sized cache itself follows its
physical mapping, so its mapping resources must fit alongside the chosen backing.
CUDA free bytes do not describe every driver resource limit.

Address reservations are established before allocation. Allocation, payload
loading, kernel loading, and execution preparation each run concurrently across
ranks, joining all rank threads between stages. Loading retains a process-wide
16 MiB pinned staging bound and displays aggregate progress for each stage.
Serving uses ordinary shared pointers; no IPC import,
Python process, or socket protocol is involved. Each model and TP size requires
independent numerical and serving validation. The
[rank-thread design](same-process-tp.md) specifies coordination and failure
handling.

## 7. Process images

A CRIU image taken with the driver's process checkpoint support restores a
loaded Helios process bit-exactly. The restore covers every state class a
prepared model holds: tensor maps, module symbols, pinned and registered
host memory, two devices with peer access in one process, and CUDA's legacy
IPC interface across a process tree launched inside a cuda-checkpoint job. Images are not
the production path. Restore moves the same bytes a core load moves, once
into anonymous host pages and once to the device, so it is bandwidth-bound in
the same way: at a 70 GB footprint, restore takes about 29 s from an NVMe
image and about 13 s from RAM. An image is valid only on the driver build that
produced it, bakes in the Helios binary, needs root and CRIU on the host,
holds the whole device footprint in host memory during dump and restore, and
is corrupted if any thread touches GPU-side driver state during the
checkpoint window, including a thread polling `cuEventQuery`.

Images are a validation tool: image a loaded Helios once, and after a
kernel, driver, or loader change compare a fresh load's replay against the
restored image.

## 8. Limitations

- Full-model relocation requires complete pointer and tensor-map bindings in
  parameters, persistent storage, and module globals. The loader accepts typed
  relocations, but the model exporter preserves addresses for opaque resources,
  so a core loads only at its recorded addresses.
- The sm_120 TMA tile path links against driver-provided code and reserves
  about 3.6 GiB of device memory per context when loaded. The memory plan does
  not account for that reservation.
- Logical-resource cores written from allocator segments pack weights in
  address order, so a change in allocation order or size renames later blobs of
  a rank, and each exported tensor-parallel size stores a complete copy of its
  weights. Payload cores store stable layer payloads and can hold several
  prepared TP deployments in one core;
  [payload cores](core-format-design.md) specifies them and states the
  qualification of derived TP materialization.


# Source: model-contract.md

# Prepared model contract

Helios serves captured programs through one `ModelRuntime` and one `Server`.
Ignition recipes declare their inputs, storage, frontend syntax, and capacities
in a typed Protobuf `ServingContract`: `DeploymentBody.contract` in
payload-format cores and `ModelIndex.contract` in logical-resource cores
([core carriers](manifest.md#native-runtime-core)). Its versioned
`ModelContract` is decoded as `model::PreparedContract`; there is no per-model
native implementation or model-name dispatch.

The [Protobuf schema](proto/runtime_core.proto) defines the wire contract.
The [execution manifest](manifest.md) describes physical buffers, graph handles,
transport, and completion records. The
[runtime core design](../docs/runtime-core-design.md) specifies resource
ownership, signatures, loading, and cache allocation.

## Ownership and bootstrap

Recipes in `ignition/recipes/` declare semantic metadata beside their captured
catalogs. `ignition/preparation/contract.py` provides reusable declarations for
shared admission, sampling, state transfer, and paged-text components. A recipe
may bind different buffer names to the same value source. It cannot install
native scheduling or state-update code.

Build Helios with `server,runtime-core`. `NativeModel::load` selects graph
capacities, loads each rank's resources, and backs declared cache storage.
`NativeModel::manifests` exposes the resulting execution geometry.
`Bootstrap::load` validates the prepared contract and loads the tokenizer, chat
template, and typed frontend settings. `Server::start` starts the native model
workers and listener. Tensor-parallel peers on the serving host use
`RankPeers::Threads`; ranks on other hosts connect as `RankPeers::Processes`.

The native owner retains graphs, CUDA contexts, weights, cache storage, mapped
allocations, and workspaces through confirmed execution drain. Serving performs
no Python calls, CUDA allocation, compilation, or graph capture. Missing graph
variants and inconsistent contracts fail startup; requests outside prepared
capacities fail admission.

Payload cores use `CoreBody.format_version` 2 with a signed payload
envelope and unsigned `LocationSet`. Each executable resource is one zstd
level-3 frame with a signed decoded length and compressed-chunk commitments.
Execution ABI, prepared model contract, and payload format are independent
version domains. Execution ABI labels do not gate loading; the runtime validates
the declared layouts and operations. Engine upgrades must preserve support for
previously supported models without re-export.

Payload format 2 and logical-resource cores with `ProtectedIndex.version` 6
encode each executable resource as one mandatory zstd level-3 frame.
Logical-resource cores with `ProtectedIndex.version` 4 are read through the
authenticated AES-GCM chunk reader. In payload cores, the signed `ExecutableResource` binds its
stored frame, signed decoded length,
resource id and kind. `chunk_nbytes` is 4 MiB and `chunk_sha256` covers
compressed bytes with count `ceil(stored.nbytes / 4 MiB)`. The decoder window is
capped at 8 MiB and rejects truncated or extra frames, trailing bytes, and
decoded length mismatch. `authorize` requires the supplied acceptance string to
exactly equal the signed publisher namespace; signatures authenticate the stored
frame and its decoded length, while acceptance records trust and license terms.

## Serving metadata

`ServingContract` holds the served identifier and aliases, cache identity,
context and prefill extents, prepared page and snapshot capacities, selected
concurrency, speculative widths, and serving defaults. Load-time selection may
reduce captured concurrency and speculative width. Physical cache capacities
are chosen after graph loading and replace preparation's working-set counts.
History drafting is a startup option that requires enabled learned speculation
and concrete copied-token inputs in each selected wider graph. Export records
no history preference. Core defaults fill missing settings; explicit startup options take precedence.

The optional core rebuild manifest and per-rank weight catalogs describe
preparation inputs and stored tensor views. They do not select serving behavior.
Missing fields, or catalog versions unknown to a serving runtime, leave the
serving contract and replay path unchanged.

`ModelContract` contains:

| Field | Meaning |
|---|---|
| `version` | Semantic contract version, 1, 2, or 3; exporters write 3 |
| `vocabulary` | Valid sampled token range and histogram/mask geometry |
| `input_vocabulary` | Valid input range, including declared nonsampled image sentinels |
| `vision` | Feature-slot and per-window feature capacities, patch-to-feature ratio, captured patch capacities, and per-patch feature width (`patch_features`, where `0` defaults to the legacy `Bracketed` width `1176`) |
| `cache` | Logical page tokens, attention-history storage, and page-table views |
| `graphs` | Per-program operation, value bindings, persistent-state accesses, and resource dependencies |
| `frontend` | Independent parser and image implementation identifiers plus their syntax and layout data |

Every enum has an unspecified zero value, which cannot select an implementation.
Unknown identifiers, unsupported versions, and unknown semantic JSON fields are
rejected. Enum numbers are stable; removed wire fields and values must be
reserved.

## Host values and graph state

Each `GraphContract` names one captured program and declares its operation.
The operation must agree with the execution catalog. A `ValueBinding` names a
registered transport destination and an enum-selected source:

| Sources | Values supplied by shared packing |
|---|---|
| Request identity and lane geometry | Slot, generation, live-row count, query length, speculative prefix ceiling, sampling decision, and mixed prefill row |
| Tokens and positions | Prompt tokens, scored-prefill target tokens, completed pending token, prompt positions, image feature/context indices, and image feature slot |
| Cache bindings | Page tables, live state rows, restore source, snapshot destination, and consumed-token endpoints |
| Admission sampling | Seed bits, sampling parameters, output limit, EOS IDs, full prompt histogram, and grammar mask |
| Copied proposals | Candidate IDs, count, generation, consumed endpoint, and per-position grammar masks |
| Constants | Declared integer values and inactive-row padding |
| Image tensors | Named outputs of the selected image layout implementation |

Indexing is explicit: scalar, submission row, active row, physical request row,
or packed token. Active rows omit inactive tails; submission rows initialize
padding across the request capacity. Packed-token indices follow each lane's
actual token count. Integer offsets and padding are declared separately.
Omitted transfers retain device bytes; scratch buffers need no host value source.
The execution transport owns frame index and submission sequence.

`GraphContract.tuned_bindings` names persistent buffers populated by captured
startup tuning graphs. Each binding declares the buffer and its producer graph
name, matching the physical execution descriptor exactly. Producers belong to
the execution manifest's separate tuning catalog. Their outputs cannot overlap
request inputs, writable graph state, or cache storage. Startup executes required
producers before exposing the dependent serving graphs; selection logic belongs
to the captured producer. See [startup tuning bindings](manifest.md#startup-tuning-bindings).

Shared packing resolves sources, types, extents, and indexing once at startup.
It uses bounded host staging, initializes admission histograms once, and uploads
only newly assigned page-table entries. Physical slot generations invalidate
remembered page-table lengths. Buffers remain alive through execution drain.

A `StateView` describes a byte offset, row stride, and byte extent within a
registered persistent buffer. Each graph lists read, write, or read/write
accesses. Device-owned pending tokens name a readable state view. Initialization,
restoration, prefill, terminal prefill, scored prefill, resume, decode,
speculative generation, and mixed generation declare writes when they produce
that state. A host-owned pending token instead declares a value binding.
Completion dependencies are derived for each selected graph from its actual
inputs, rather than from the union of another operation's inputs.

### Optional terminal prefill

A prepared model under contract version 3 may optionally declare
`TERMINAL_PREFILL` (`GraphOperation` 14, execution graph kind
`terminal_prefill`) alongside `PREFILL` for a subset of aligned prefill token
capacities. Models with asymmetric encoder and decoder prefill use `PREFILL`
at those capacities to skip trailing continuation layers on intermediate chunks
and use `TERMINAL_PREFILL` to rebuild complete continuation state at prompt
ends, prefix-checkpoint boundaries, conditioned-window boundaries, and
penultimate chunks leaving at most the tail-protection window.

Helios derives the tail-protection window from the prepared catalog as the
largest `PREFILL` capacity absent from the `TERMINAL_PREFILL` catalog; those
smaller `PREFILL` graphs execute complete continuation state. When a model
declares no `TERMINAL_PREFILL` graphs, or omits a capacity from the terminal
catalog, Helios falls back to `PREFILL` with no contract version change.

### Complete speculative generation

`SPECULATIVE` is one complete captured generation operation: proposal generation,
optional confidence and prefix allocation, target verification, and accepted-state
commit. There are no standalone proposal or verification operations. `DECODE`
remains ordinary one-token generation. Width-one speculative programs draw no
proposals and preserve the draft context needed for wider rounds.

Each speculative descriptor declares four independent physical extents:

| Extent | Metadata | Meaning |
|---|---|---|
| B | `batch_capacity` | Captured request rows |
| D | `draft_tokens` | Actual proposal draws performed by the captured program |
| W | `token_capacity` / `verify_tokens` | Per-request target capacity, including the pending token |
| P | `packed_token_capacity` | Total target rows, explicit even when P = B × W |

D is not inferred from W: rectangular programs usually have D = W − 1, while a
confidence program can generate a full block and verify a shorter useful prefix.
Lane limits cannot exceed `min(D + 1, W)` or request output/context limits.
The host chooses the cohort and physical program from completed observations
before that program generates proposals.

A speculative program binds exactly one length source. `QUERY_LENGTH` supplies
exact host-selected per-lane lengths whose total fits P. `SPECULATIVE_PREFIX_LIMIT`
supplies immutable ceilings; the captured program writes actual query lengths
and allocates causal prefixes within P. The ceilings may sum to more than P,
so cache reservations must cover each lane's full ceiling. These bindings derive
allocation ownership without a model flag or model-name branch.

Device allocation consumes fresh causal confidence within the complete graph.
Every lane starts with one pending position. Allocation selects the highest
immediate-frontier survival probability, multiplying FP32 confidence values in
FP64. Ties prefer shorter prefixes and then original request slots. Later
confidence cannot admit a predecessor. Rank-zero confidence is broadcast before
allocation, and validation agreement suppresses commit on all ranks if a rank
rejects the cohort. Allocation consumes no random draws; the captured proposal
and target programs retain their declared RNG reservations.

A program producing confidence declares `confidence_width`, equal to its actual
D. `proposal_confidence` is contiguous FP32 storage with shape
`[2, request_slots, draft_capacity]`; the capacity covers every declared output
width. Frame index selects the completion frame, and submitted rows retain their
lane order. There is no unframed confidence layout.

The single terminal completion reports actual offers, accepted drafts, and
emitted tokens. Helios validates each offer against its reserved lane ceiling
and the aggregate P before updating request state. Compatible decode and
speculative programs may occupy both execution frames. Host-fed pending tokens,
grammar, host stops, history inputs, unknown or stale costs, and operations that
change phase require completion feedback. Cancellation suppresses publication
while retaining slots, pages, mailboxes, scratch, and captured owners through
the terminal fence. Engram uses two host staging frames per table; a frame cannot
be reused until every participating rank retires its consumer.

`state_rows_per_request` is a per-graph storage requirement. The runtime uses the
maximum among selected graphs to partition execution and snapshot rows. It is
not a model capability flag. Captured programs perform state updates and accepted
speculative-state commits; native code manages the declared storage.

## Attention histories and cache policy

`CacheContract.page_tokens` is the logical token count represented by one page
ID. History regions identify paged key/value, paged latent, sliding-window,
recurrent, or continuation storage. Paged regions name their actual cache planes
and compression ratio in tokens per record. Sliding windows declare their token
extent. Continuation rows preserve partial pages, recurrent and compression
state, saved hidden vectors, and other histories computed by captured programs.

Each page-table view declares its destination buffer and page offset. A shifted
draft view therefore expresses the extra page it references without selecting
policy by model family. Shared allocation, prefix reuse, eviction, preemption,
readmission, and offload consume the same storage contract.

A completion cursor names committed state and its lag behind target consumption.
For a successful speculative lane, the reported draft cursor must equal
`max(consumed_tokens - lag_tokens, 0)`. A graph with no draft cursor reports -1.
Sampled IDs must fit the vocabulary; the ABI6 reserved model field remains -1.
The scheduler independently validates generations, submission order, accepted
counts, and request endpoints before retiring any lane.

Snapshots preserve complete committed state at exact token endpoints. Immutable
checkpoints own complete pages; partial-page payloads remain in continuation
storage. Restore copies those payloads to private writable pages. Cancellation
and preemption retain resources through their final GPU fence. Failed execution
cannot publish a successful checkpoint.

## Frontend implementations

Tool parsers, reasoning parsers, image preparation, and image layouts each have
an independent enum selector. Implementations are reusable syntax or image
algorithms, not model identities. Qwen Coder function tags, GLM argument tags,
and DSML tool syntax may be paired independently with think-tag reasoning.
XTML think reasoning requires the XTML tool parser.
Wrapping newlines, tag separators, assistant boundaries, and reasoning terminal
markers are explicit syntax data. A reasoning terminal marker must be the
declared tool syntax's opener. Reasoning delimiters that the frontend tokenizer
encodes as one token delimit output only when generated as that token. A close
delimiter generated as its token ends reasoning once; a later one is protocol
markup that the parser drops instead of emitting as answer content, while a
plain-text spelling that is not the token remains text. A structured answer
stays an opaque grammar-constrained document, so literal delimiters inside it
remain answer text.

The shared prompt path determines initial reasoning state from an open assistant
envelope, excluding completed user, tool, and assistant messages. When a template
resumes the assistant turn after an embedded tool response, only text after the
last message end marker can open reasoning. For a Jinja prompt the shared path
finds these markers in the rendered text and ignores a spelling that request
text wrote (`RenderedPrompt::ordinary`). A segmented Jinja template (such as Kimi's)
records no ranges. Neither do the DeepSeek encoders, which require a generation
header that follows all request text and reject continuation, or the TML
encoder, which decides from control token IDs and tokenizes request text as
ordinary text. Prefix-boundary
rules declare message roles and rendering constraints. Image token layout data
declares feature IDs and atomic spans; custom image layout code produces token
positions, feature mappings, and vision tensors. The generic graph packer binds
those tensors to declared destinations.

Recipient-header reasoning uses `<|start|>assistant to=RECIPIENT<|message|>`
frames. The `self` recipient carries reasoning; `commentary` and `user` carry
visible content. Tool recipients contain ATEM `<atem:function_calls>` blocks
with named invocations and schema-typed scalar or JSON parameters. These two
syntax identifiers are paired because their parser consumes complete recipient
frames. A frame carries one invocation; parallel calls use consecutive assistant
frames. The generic `tool` recipient accepts the request's registered invocation
names. A named tool recipient requires the invocation to match that exact name.
`<|eom|>` closes an internal message and permits another assistant
header. Generation ends only at the core's EOS IDs. Header controls delimit
frames only when observed as their tokenizer tokens. An initially open
`<|start|>assistant` header accepts the generated recipient suffix; assistant
continuation starts inside the prepared reasoning, content, or tool body.
Structured-output grammars preserve recipient frames and constrain the user
answer while allowing the registered tool recipients.

`OutputPipeline` selects reusable parsers. The shared presentation layer emits
JSON or SSE while preserving streamed tool IDs and argument fragments. The same
reasoning/tool envelope constrains structured output through llguidance; literal
tags inside a structured answer remain answer text. EOS, output limits, user
stops, cancellation, and execution failures retain distinct termination semantics.

The only runtime frontend assets are tokenizer data and the chat template.
EOS tokens, template tokens, image settings, and complete sampling defaults are
typed Protobuf metadata. Recipes declare model-card sampling recommendations;
Helios reads no checkpoint config files or model cards. Explicit request values
win over prepared defaults.

Frontend identifiers cannot select scheduling, cache policy, text-graph input
packing, or completion behavior. Boolean flags, callbacks, schema names, and
other enum values cannot disguise per-model runtime policy. Every field must
state a concrete syntax, storage, geometry, or dataflow requirement whose meaning
is independent of model identity.

## String stops

`stop` accepts null, one nonempty string or an array of up to four nonempty
strings totaling at most 4096 UTF-8 bytes. An empty array disables string stops.
String stops cannot be combined with token-stop IDs/sequences or structured
output. Matching uses incremental decoded text, including reasoning and tool
envelopes, before presentation. The first completed match removes the matched
string and its suffix, including text within the same sampled token. Partial
UTF-8 and overlapping stop prefixes remain buffered until resolved. Normal
EOS or output-limit termination flushes an unmatched prefix.

String stops use the host-stop scheduler barrier: width one and one outstanding
round while such a request is active. The worker determines the match before
submitting another round. Usage and raw-token observation count the complete
sampled token crossing a stop; visible text excludes the stop. The response
finishes with `stop`, including responses containing earlier completed calls.
A matched stop cancels the private publication candidate after its GPU fence;
previous immutable cached prefixes remain unchanged.

## Token and timing observation

Chat requests may set `return_token_ids=true`. JSON responses include
`prompt_token_ids` at the top level and raw generated IDs in
`choices[0].token_ids`. SSE includes prompt IDs in its first chunk and emits
one metadata-only chunk per generated ID, with `delta={}` and
`choices[0].token_ids=[id]`. Text, reasoning and tool deltas carry no duplicate
IDs. Observations include EOS and tokens omitted by stop-token presentation.
They retain normal EOS termination, prefix lookup, output limits and scheduling.

`return_token_timestamps=true` requires `return_token_ids=true` and adds an
aligned `choices[0].token_timestamps_ns` array. These host timestamps mark
validated active-request completions immediately after `scheduler.complete`,
before grammar advancement, stop handling or output parsing. They do not mark
GPU kernel completion or socket delivery. Nanoseconds are relative to a
process-local monotonic origin initialized at native runtime startup. Unobserved
requests read no per-token clock and emit no observation events.

Observed terminal responses include `reused_prompt_tokens` and ordinary token
usage. Timed responses also include one top-level `performance` object with
`ingress_ns`, `enqueue_ns` and `reused_prompt_tokens`. Ingress is chat-handler
entry after HTTP JSON decoding, before waiting for frontend preparation;
enqueue is immediately before submitting the prepared request to the model
queue. Both timestamps use the token timestamp origin.

`stream_options.include_usage=true` emits a final usage-only SSE chunk with
`choices=[]` before `[DONE]`; preceding chunks have `usage=null`. Otherwise an
observed stream includes usage on its terminal choice chunk. Observation flags
and `include_usage` accept only booleans or null; null is equivalent to false.
The response event budget includes one observation per generated token when
requested, in addition to presentation events. Observation changes no CUDA
graph, device allocation or replay ABI.

`stop_token_ids` and `stop_token_sequences` accept explicit vocabulary IDs.
At most sixteen sequences of at most 64 tokens are supported. Matching tokens
are omitted from presentation; pending prefixes are buffered until resolved.
A host stop cancels remaining scheduling and discards the private unpublished
candidate. It does not rewrite consumed model history or free in-flight storage.

HTTP admission allows at most `queue_capacity + max_active` requests, including
CPU preparation, queued generation, and streamed responses awaiting delivery. Admitted
requests wait asynchronously for one of `frontend_workers` CPU preparation
slots. The native ingress channel and pending admission deque each hold at most
`queue_capacity` requests. A dropped response cancels its request. Each response's
event queue can hold its complete validated output budget, optional token
observations and prompt scores, and terminal events. Queue storage grows as
events arrive; it is not allocated at the full capacity on admission. A connected
reader may pause and resume without losing output or blocking graph scheduling.
Finished responses release model slots and KV resources but retain their host
admission permit until the reader releases the response. This bounds retained
output by admitted requests and their prompt and output limits. The native
`event_capacity` setting is a minimum, not a cap on a response's event budget.
HTTP shutdown allows five
seconds for connection drain, then drops remaining connections; CUDA ownership
remains governed by its separate stream-drain confirmation.

Full HTTP ingress returns 429; invalid request preparation returns 400.
Scheduler admission rejection returns 503 for nonstream requests. Temporary
page shortages wait for shared cache reclamation and preemption. Admission
rejection does not cancel other requests or mark the model unhealthy. Model execution, device and output errors
return 500. After SSE headers have been sent, either admission rejection or
execution failure emits one terminal `error` event under HTTP 200, without
`[DONE]`. Admission rejection uses a distinct native event; error text does not
determine the status code.

`/metrics` exposes native Prometheus counters and gauges for request lifecycle,
graph launches, prefix reuse, snapshot publication and eviction, and resource
capacity. Metric labels contain no request identifiers, prompt contents, or token IDs.
`flare_mixed_grammar_decode_steps_total` counts successful decode submissions
whose actual request lanes include both constrained and unconstrained requests.
`flare_constrained_max_inflight` records the maximum outstanding executor
frames immediately after a successful constrained submission. It is zero before
any constrained submission and must remain one afterward. Both measurements
cover the lifetime of the native model worker.


# Source: design-review.md

# Commit design review

Every commit requires review of its staged diff and final commit message against
the principles below.
They summarize [the core design](core-design.md) and [repository guidance](../AGENTS.md).
Consult those specifications for details relevant to the change.

Helios's shared runtime policy and separation from model computation are
non-negotiable. Reject changes that violate this boundary even when tests pass,
performance improves, or the implementation is described as temporary. Delivery
pressure and intended cleanup do not waive the requirement. Resolve violations
before committing; a design acknowledgment cannot authorize them.

## Principles

1. **Keep Helios as simple as possible.** Model-specific execution behavior,
   composition, state-update computation, and optimization belong in Ignition and
   its captured programs. Limit native specialization to concrete cache storage
   requirements and graph cache bindings. Express differences through cache
   schemes and prepared layout metadata reusable across models. Native code
   manages declared model-state storage without implementing per-model algorithms.
   Introducing a captured-graph operation family requires prior explicit approval
   from project owner **Luke Alonso <lalonso@gmail.com>**. Shape and capacity
   variants are allowed within an unchanged operation contract. A new operation
   contract requires approval even if it reuses a graph kind or enum value.
   A design acknowledgment does not grant approval.
   Ignition alone owns which graph catalogs and batch capacities to prepare.
   Helios and direct-execution scheduling must enumerate available graphs, batch
   capacities, and shapes directly from prepared model core metadata; they must
   never hardcode, require, or branch on a fixed enumeration of expected or
   desired batch capacities or graph shapes (such as power-of-two or intermediate
   bucket lists). Validate only structural bounds and forward-progress existence,
   and let the scheduler operate over whatever valid graphs the core provides.
   Reject any change that adds or expands a hardcoded batch-capacity or
   graph-shape list in Helios or in the direct-execution policy.
2. **Python prepares; Rust serves prepared graphs.** Serving has no Python
   callbacks, eager model fallback, runtime compilation, recapture, or steady-state
   GPU allocation. Admission reserves resources and rejects unsupported features
   and capacities explicitly.
3. **Preserve canonical model semantics and shared mechanisms.** Reuse Transformers
   forwards where their dataflow fits; replace the smallest coherent module needed.
   Recipes (in `local-inference-lab/hyperflare-recipes` or external recipe
   repositories) own model composition and checkpoint mapping. Reusable
   projections, experts, collectives, and model execution blocks belong in
   `hyperflare_recipes/components/`; Helios-ABI runtime interface components
   belong in `ignition/components/`.
   Native transport, scheduling, cache ownership, input packing, frontend processing,
   and request handling stay shared; use prepared metadata and frontend assets
   to express model-dependent behavior. Admission, page reservation and growth,
   eviction, preemption, readmission, and offload must not branch on model or
   recipe identity or capability flags that encode model allowlists. Differences
   must follow concrete cache storage or execution constraints consumed by shared
   policy. Trace runtime fixes across supported cache schemes and apply them to
   every compatible contract; a single-model reproducer does not justify a
   single-model implementation.
   `PreparedContract` contains typed prepared inputs, storage, dependencies, and
   frontend metadata; there is no per-model native trait.
   Reject per-model boolean policy flags, including `supports_*`, `can_*`, and
   default-false opt-ins. Enums, callbacks, schema names, and metadata fields
   cannot serve as alternative model allowlists. Review each member and its
   consumers for a concrete meaning independent of model identity.
4. **Use FlashInfer/b12x and NVIDIA directly.** Target SM103/SM120/SM121, reuse proven
   operators and sampling, and avoid interchangeable backends or portability layers.
   Retain internal paths required to load and serve previously supported models.
   Model core compatibility is required by principle 13.
5. **Finish preparation before capture.** Constructors declare operations; one
   preparation batch tunes the complete shape catalog. Size scratch from tuned
   plans, refresh bindings, compile complete forwards, and warm every variant
   before capture. TP forwards compile once, sharded across ranks; every rank
   binds the same artifacts and captures.
   Captured startup tuning graphs may select persistent binding values from
   prepared candidates before serving; compilation and capture remain preparation work.
6. **Make storage and lifetimes explicit.** Concurrent work has disjoint scratch
   and preserved fork/join dependencies. Values surviving graph boundaries use
   persistent storage. Never reuse inputs, pages, or slots while queued work or
   transfers reference them. Drain native work before releasing resource owners.
7. **Preserve complete committed state.** Prefix reuse, branching, restore, and
   speculative rollback preserve every relevant history, partial page, and saved
   hidden vector. Distinguish consumed tokens, pending tokens, and visible output.
   Published checkpoints are immutable; inactive rows perform no state mutation.
8. **Budget physical memory across the lifecycle.** Bound loading, tuning,
   compilation, capture, and serving storage. Shared CPU/GPU DRAM is one budget.
   Account for duplicate representations and retained temporary owners. Release
   compiler resources before materializing preparation caches.
9. **Preserve checkpoint precision and numerical contracts.** Read quantization
   from checkpoint metadata. Never silently requantize or rescale weights to enable
   fusion. State transfers and metadata are exact; floating-point comparisons use
   operator-specific precision and measured reduction repeatability.
10. **Use explicit configuration.** Settings belong in recipe declarations,
    configuration files, or CLI flags; explicit user values win over defaults.
    Environment-variable behavior switches are prohibited except for the documented
    CUDA device selection and dependency setup policies.
    Read the model card and manually verify sampling defaults in each Ignition
    recipe; never derive sampling policy from checkpoint config files or another
    model. Persist complete sampling defaults and only consumed structural
    frontend settings in typed Protobuf fields. Runtime assets are limited to
    the tokenizer and chat template. Clamp request distribution parameters to
    recipe-declared model-author ranges, or to their defaults when ranges are
    absent. Seed remains request-controlled.
11. **Optimize the complete GPU computation.** Consider compatible projection and
    residual/normalization fusion, independent branch overlap, and TP vocabulary
    sharding. Preserve strides, precision, mutations, and scratch lifetimes across
    every affected capacity. Let b12x autotune rather than pinning plans to hide
    integration defects. Width-one speculative execution uses decode work while
    retaining the draft context needed to resume wider rounds.
12. **Validate the real path and report evidence honestly.** Exercise affected
    shapes, tails, inactive rows, graph transitions, cache boundaries, request
    lifecycle, and allocation stability. Preserve native frontend and request-local
    sampling semantics. Performance claims require equivalent baselines, complete
    GPU steps across all ranks, and actual Helios service measurements. Comparisons
    against other runtimes must use exported cores with `flare run`;
    `ignition debug-serve` timings are diagnostic only. Correctness
    failures block performance claims; keep raw measurements and disclose unrun
    checks and material limitations. Satisfy every applicable layer of the
    [testing hierarchy](#testing-hierarchy).
13. **Preserve model core compatibility.** Every engine version must load
    models supported by previous engine versions without re-export, re-signing,
    or graph changes. Execution ABI numbers are descriptive metadata, not loading
    gates. Validate actual operations, buffers, capacities, dependencies, signatures,
    and resources. Protobuf additions must preserve existing behavior through
    compatible defaults; an absent or zero completion token capacity means eight.
    Reserve removed wire identifiers and retain readers and tests needed by
    existing cores. Validate previous cores through loading and serving.
14. **Restrict Claude Opus 5.5 authorship of CUDA kernels and model optimizations.**
    Claude Opus 5.5 is not reliable for low-level kernel changes in this
    project. It must not design or implement low-level CUDA kernels
    (CUDA C++, PTX, CuTe DSL, or Triton) or changes to existing model fusion and
    GPU execution optimizations, including projection packing, fused arithmetic,
    stream overlap, and scratch aliasing in optimized model paths. Do not
    incorporate its generated changes to these mechanisms through another
    contributor or agent. General PyTorch modeling, recipe integration,
    checkpoint loading, frontend processing, preparation orchestration,
    CLI/runtime work, tests, and documentation are permitted when they do not
    design or change those restricted mechanisms.
15. **Reject scope expansion and weakened constraints.** Apply the
    [contribution rejection criteria](../AGENTS.md#contribution-scope-and-rejection-criteria)
    to code, tests, and documentation. Single-host and cross-node preparation
    and serving are in scope. CPU or non-NVIDIA execution, interchangeable
    backends, training, multi-model hosting/routing, unrelated service APIs,
    and general-purpose cluster orchestration require an explicit maintainer
    decision before implementation. Feature requests, performance gains,
    passing tests, flags, and temporary paths cannot waive architectural
    invariants. Reject changes that bypass validation, conceal unsupported
    behavior, weaken numerical or lifetime contracts, or shift model computation
    or policy across the preparation/runtime boundary. Do not make a violating
    contribution acceptable by weakening its governing rule.
16. **Write without hidden context.** Read and apply the
    [repository prose skill](../.agents/skills/repo-prose/SKILL.md). Review changed
    prose and the final commit message for an audience without the development
    conversation. Commit message bodies and PR descriptions must follow the
    [required explanation scheme](../AGENTS.md#required-pr-descriptions), in order:
    **why the change is needed and why this approach; what exactly changed;
    the claimed benefit or result; and the supporting evidence.** Require an
    explicit before/after explanation and distinguish expected benefits from
    measured results. Connect evidence to claims and disclose material limitations.
    Reject messages that leave these answers implicit, omit them, or present them
    out of order. A reviewer must not need the diff or development conversation
    to reconstruct the argument. Scale detail to the change. Particular headings
    are not required. Reject unexplained references and unsupported claims in all
    changed prose. Rewrite deficient text before committing or publishing.
    PR descriptions, comments, and agent reports require prose review before
    publication.
17. **Give a Discord contact on PRs and issues.** Every PR and issue description
    has a line after the technical explanation that gives the opener's Discord
    username, or states `Discord: no username provided` when the opener provides
    none. Never omit the line. An agent gives the username of the person it acts
    for and asks that person when it does not know it; never guess a username.
    Follow
    [contact on PRs and issues](../AGENTS.md#contact-on-prs-and-issues).

## Testing hierarchy

Software verification progresses through three layers, each establishing a
distinct property. Every layer affected by a change is mandatory, and passing a
lower layer never substitutes for a higher layer's requirement. Select the
required checks from the properties at risk, following
[verification guidance](verification.md). Hardware execution, core
compatibility, and serving benchmarks remain governed by principles 12 and 13.

1. **Crate unit and contract tests (CPU).** Run `cargo test --locked --release`
   on every affected Rust crate (`eos`, `selene`, `selene-manager`, `helios`
   with `--features runtime-core,server`, `flare`, `flare-cli`, and
   `heliopause`, matching
   [the native-serving workflow](../.github/workflows/native-serving.yml)) and
   `pytest` on affected Python suites (`tests/cli`, `tests/preparation`, and
   component and scheduler tests). `cargo check` does not substitute for
   `cargo test`. Tests must exercise the actual production entry points,
   validate rejection without partial mutation, and avoid mocks or source-text
   checks that bypass runtime behavior. Changes to cross-rank dispatch or
   transport coordination (`helios/src/execution/{threaded,parallel,roce}*`)
   require a multi-thread CPU test with a blocking cross-rank barrier coupling
   rank-zero local submission with peer commit handlers, proving that peer
   `Commit` publication precedes rank-zero local CUDA launch even when local
   submission blocks waiting for peer ranks.
2. **Scheduling simulator and mathematical references.** Changes to graph
   selection, service pricing, timing estimation, refresh or exploration
   budgets, or cohort algorithms must be evaluated against the Python simulator
   and reference solvers in `scripts/scheduling_sim/`
   ([scheduling theory](scheduling-theory.md),
   [scheduling utility](scheduling-utility.md), and
   [the scheduling oracle](scheduling-oracle.md)). Changes to timing
   estimation or funded refresh require running the screening and 64-seed
   validation catalog in `scripts/scheduling_sim/learning.py` (stationary
   workloads, idle transients, poisoned observations, missing timings, and
   recovery fixtures). Do not diverge Helios from the simulator's qualified
   policy without updating and validating the rule across that catalog.
   Simulator results do not establish native runtime behavior or GPU
   performance.
3. **Formal lifecycle conformance, sequential proofs, and mutation testing.**
   Follow [Helios lifecycle verification](../verification/helios-lifecycle/README.md):
   - Run the TLA+ models and Rust trace-conformance suite
     (`python3 verification/helios-lifecycle/check.py`) whenever changing
     admission, fences, generations, cancellation, speculation accounting,
     cache compaction, snapshot aliases, response buffering or ownership,
     offload aggregation, readiness, or rank coordination. Observed-edge
     conformance harnesses and mutation guards must execute the production
     coordinator entry points (such as `coordinate_step` and
     `commit_and_launch`), not only hand-written replays of low-level atomic or
     channel primitives, and must model rank-zero local CUDA launch as a
     distinct phase after peer commit publication.
   - Run the Kani sequential proofs
     (`cargo kani --manifest-path helios/Cargo.toml --lib`) whenever changing
     completion-vector validation, prepared completion contracts, state-view
     extent arithmetic, or sequential validators whose safety must hold over
     an input domain.
   - Run mutation testing (`check.py --mutations` or `cargo-mutants`) when
     adding or changing safety guards to verify that the checks detect
     plausible implementation faults.
   Formal checks do not establish CUDA ordering, kernel arithmetic, or thread
   interleavings outside their modeled domain.

**Mandatory enforcement and non-substitution:**

- **Never touch covered code without running and updating its simulator and
  formal checks.** Modifying the Helios scheduler, admission, speculation,
  cancellation, cache ownership, completion validation, readiness, or rank
  coordination without running—and updating when behavior, transitions, or
  supported bounds change—the applicable TLA+ models, Rust conformance
  fixtures, Kani harnesses, and scheduling simulator is a blocking design
  failure, regardless of whether CPU unit tests pass.
- **Keep formal bounds aligned with runtime capabilities.** When a change adds
  protocol states or extends supported runtime geometries beyond an existing
  model's or harness's bounds (for example, wider speculative verification
  widths or additional lifecycle transitions), update the model, conformance
  fixture, or Kani harness to cover the added domain rather than leaving it
  unverified.
- **Disclosure does not excuse skipping runnable CPU checks.** All three layers
  run without a GPU or model checkpoint. Leaving an applicable crate test,
  simulator sweep, TLA+ conformance run, or Kani proof unrun blocks commit and
  PR acceptance; noting it as a limitation does not make the omission
  acceptable.
- **Multi-GPU collective execution is mandatory for TP dispatch and transport
  changes.** Replacing or reordering cross-rank launch, commit, cancellation,
  or drain paths in `helios/src/execution/{threaded,parallel,roce}*` requires
  an explicit before/after cross-rank happens-before analysis and live
  multi-GPU execution of real collective graphs (for example, serving a
  multi-GPU exported core through `flare run`), not only independent per-rank
  synthetic graphs. Disclosing busy or unavailable GPUs does not waive this
  requirement for changes to TP execution paths.
- Pure documentation and formatting edits require inspection and applicable
  existing checks; they do not require simulator, formal, or GPU runs.

## Review and acknowledgment

1. Inspect `git diff --cached`. Apply every relevant principle, fix violations,
   and obtain any required graph-family approval before committing. Validation
   requirements apply to the affected behavior, following the
   [testing hierarchy](#testing-hierarchy). Documentation changes do not
   require GPU tests.
2. Read the staged checklist with `git show :docs/design-review.md`. When changing
   this document, stage the intended version before reviewing and acknowledging it.
   Also read the staged prose skill with
   `git show :.agents/skills/repo-prose/SKILL.md` and apply it to the staged prose
   and final commit message.
3. Review the final commit message body against the four-part scheme in principle
   16. Read it independently of the diff and confirm that each answer is explicit
   and in the required order. Check the stated validation and material limitations
   against the work performed. **Do not add the design acknowledgment until the
   message passes this review.** Rewrite failures and review the revised message.
   Adding headings or an acknowledgment does not repair missing explanations.
4. Compute SHA-256 over the exact staged document bytes and take its first two
   bytes as four lowercase hex characters:

   ```sh
   python3 - <<'PY'
   import hashlib
   import subprocess

   document = subprocess.check_output(["git", "show", ":docs/design-review.md"])
   print(hashlib.sha256(document).hexdigest()[:4])
   PY
   ```

5. Add exactly one acknowledgment to the final commit-message trailer block,
   separated from the body by a blank line:

   ```text
   Design-Signed-Off-By: <reviewer identity>; design-review=<four lowercase hex digits>
   ```

   Use the reviewing agent's name and model, or the human reviewer's identity.
   The acknowledgment means: **I read the staged checklist and prose skill,
   reviewed the staged diff and final commit message against every applicable
   principle, verified that the commit message body explains the rationale,
   exact change, claimed benefit or result, and supporting evidence in that
   order, found no unapproved design violations, and accurately disclosed
   validation and material limitations.**

Read and review before acknowledging. Do not automatically insert the footer or
copy an acknowledgment from another commit. A missing or rejected acknowledgment
requires completing this workflow before retrying.

**An agent must never sign off on a change that violates any core principle in
this document.** A `Design-Signed-Off-By` signature makes the signing agent
responsible for the attestation. If a change violates a principle—even when
requested by a contributor or when tests pass—refuse to sign off, report the
concrete violation, and do not add the trailer until the violation is resolved
(or, where explicitly permitted above, approved by the project owner).

## Hook installation

Cloning carries the tracked `.githooks/` files but does not activate them. Agents
must check installation on entering a clone or worktree and after pulling changes.
Linked worktrees normally share hook configuration with their main clone.

The executable `.githooks/commit-msg` requires Python 3 and Git. Inspect
`git config --show-origin --get core.hooksPath` and the directory reported by
`git rev-parse --git-path hooks` for active hooks. If none need preserving, enable
the repository hook in the clone with:

```sh
git config --local core.hooksPath .githooks
```

Preserve existing active hooks by integrating the design check instead of
overwriting or disabling them. The hook checks the final trailer against the
staged checklist, rejects absent or invalid
acknowledgments, and leaves the message unchanged. Its errors do not supply the
expected digest or a ready-to-paste acknowledgment. Local hooks can be bypassed
with `--no-verify`; the acknowledgment is an attention check, not proof of review.
