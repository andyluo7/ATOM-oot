# Running ATOM inside the upstream vLLM container (pip-install OOT plugin)

This PoC makes ATOM usable as a **pip-installable out-of-tree (OOT) plugin on top
of the latest *upstream* vLLM ROCm container** — instead of consuming the bespoke
`rocm/atom-dev:vllm-*` images. The end state is the same: `vllm serve <model>`
runs ATOM's optimized model / attention / AITER-kernel path, while vLLM remains
the framework (API server, CLI, engine, scheduler, KV-cache, CUDA graphs).

This is the developer-friendly framing: **"upstream vLLM + an ATOM optimization
wheel"** rather than "a separate ATOM distribution that happens to expose a vLLM
CLI."

> Why this works at all: ATOM declares the official vLLM plugin entry points
> (`vllm.platform_plugins`, `vllm.general_plugins`). When `atom` is installed in
> the same environment as `vllm`, vLLM auto-discovers and activates it at
> `vllm serve` startup. See ATOM RFC
> [#201](https://github.com/ROCm/ATOM/issues/201) and `docs/vllm_plugin_backend_guide.md`.

---

## TL;DR

```bash
# 1. Build the wheel from this repo (any machine — pure Python, no GPU/ROCm needed)
./scripts/oot_pip/build_atom_wheel.sh --src . --out ./dist

# 2. Launch the latest upstream vLLM ROCm container
docker run -it --device=/dev/kfd --device=/dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  --shm-size 16g --ipc host --network host \
  -v "$PWD:/poc" rocm/vllm:latest bash

# 3. Inside the container: install ATOM into vLLM, then smoke-test
cd /poc
./scripts/oot_pip/install_atom_into_vllm.sh dist/atom-*.whl
./scripts/oot_pip/smoke_serve.sh         # MODEL=Qwen/Qwen3-0.6B by default

# 4. Serve normally — ATOM activates automatically
vllm serve Qwen/Qwen3-0.6B --trust-remote-code
#   look for:  INFO atom: Use atom attention backend
```

To run **pure vLLM** without ATOM (debugging / A-B):
```bash
export ATOM_DISABLE_VLLM_PLUGIN=1
```

---

## Deliverables in this PoC

| File | Purpose |
|---|---|
| `dist/atom-*.whl` | Pre-built pure-Python ATOM wheel (carries the vLLM entry points) |
| `scripts/oot_pip/build_atom_wheel.sh` | Build the wheel from any ATOM ref (no GPU/ROCm/Rust) |
| `scripts/oot_pip/install_atom_into_vllm.sh` | Install wheel + `amd-aiter` + reconcile deps inside a vLLM container |
| `scripts/oot_pip/smoke_serve.sh` | Launch `vllm serve`, assert ATOM activation + a working completion |
| `.github/workflows/atom-vllm-oot-poc.yaml` | CI: build wheel (any runner) + smoke on a self-hosted AMD GPU runner |

---

## 1. Build the wheel

ATOM's vLLM-plugin path is **pure Python** — all GPU kernels come from the
separate `amd-aiter` package, and the only native component (the Rust `atomesh`
mesh server, gated by `ATOM_MESH_BUILD=1`) is not on the plugin path. So the
wheel builds on any OS/arch:

```bash
# From within the ATOM repo, build the checked-out source:
./scripts/oot_pip/build_atom_wheel.sh --src . --out ./dist --version 0.1.0
# ...or build any published ref without a local checkout:
./scripts/oot_pip/build_atom_wheel.sh --repo https://github.com/ROCm/ATOM.git --ref main --out ./dist
```

The script verifies the wheel exposes both vLLM entry-point groups before
finishing. Output: `dist/atom-<version>-py3-none-any.whl`.

> The wheel is published as `atom` (the project's `pyproject.toml` name). Note
> the name `atom` on **PyPI** is an unrelated package, so this wheel is consumed
> from the local file / a private index, not `pip install atom`. Promoting it to
> a public index would require a distinct name (e.g. `amd-atom`) — see
> [Limitations](#limitations).

## 2. Install into the upstream vLLM container

Run `install_atom_into_vllm.sh` **inside** the running `rocm/vllm:latest`
container. It performs the dependency reconciliation that the official OOT image
does at build time, applied in reverse (we start from vLLM, not from the ATOM
base image):

1. **Sanity check** — confirms a ROCm torch build + vLLM are present.
2. **Compatibility check** — prints the running vLLM version and (if provided)
   the vLLM commit ATOM targets, warning on mismatch.
3. **AITER reconciliation** — ATOM imports symbols (e.g. `topk_gating`) that only
   exist in a **source build of ROCm/aiter**. The `amd-aiter` wheel bundled in
   upstream vLLM images (e.g. `0.1.13`) lacks them. The script detects the
   missing symbol and, if needed, builds aiter from source at `AITER_COMMIT`
   (ATOM tracks aiter `main`). This is the heaviest step (compiles the aiter
   extension; with `AITER_PREBUILD_KERNELS=0` the GPU kernels JIT-compile lazily
   on first inference instead of upfront).
4. **ATOM wheel + `transformers==5.2.0`** — installs the wheel, then forces
   ATOM's transformers pin (the official image strips vLLM's transformers pin so
   ATOM's wins).
5. **Verify** — ATOM imports, both entry points are discoverable, vLLM still
   imports cleanly.

```bash
# defaults shown; override via env
TRANSFORMERS_SPEC=transformers==5.2.0 \
AITER_REPO=https://github.com/ROCm/aiter.git \
AITER_COMMIT=main \
AITER_GPU_ARCHS="gfx942;gfx950" \
AITER_PREBUILD_KERNELS=0 \
ATOM_TARGET_VLLM_COMMIT=0b3ba88f165976e77ca5e6a7a3f5bba4562b80af \
./scripts/oot_pip/install_atom_into_vllm.sh dist/atom-0.1.0-py3-none-any.whl
```

> **Why source-build aiter?** Validation against `vllm/vllm-openai-rocm:v0.22.1`
> showed the plugin installs and *activates* cleanly (entry points discovered,
> models registered), but model load then died on
> `ImportError: cannot import name 'topk_gating' from 'aiter'` — the image's
> `amd-aiter 0.1.13` predates/omits that symbol. Source-building ROCm/aiter
> (what ATOM's own images do) resolves it. If a future `amd-aiter` wheel exports
> the required symbols, set `AITER_REQUIRED_SYMBOLS=""` to skip the source build.

## 3. Serve & verify

```bash
vllm serve Qwen/Qwen3-0.6B --trust-remote-code \
  --tensor-parallel-size 1 --max-model-len 4096
```

ATOM logs its activation:
```
INFO atom: Register model Qwen3ForCausalLM to vLLM with atom.plugin.vllm.model_wrapper:ATOMForCausalLM
INFO atom: Use atom attention backend
```

`scripts/oot_pip/smoke_serve.sh` automates this: it waits for `/health`, greps the log
for the activation markers, and issues a `/v1/completions` request.

## Matching versions for performance parity

Functional ≠ performant. For complex models (e.g. DeepSeek-V4-Pro with CSA
indexer + hash-routed FP8/FP4 MoE), ATOM is **tightly coupled to a specific
aiter commit** — using `AITER_COMMIT=main` (HEAD) can crash the engine on the
first forward pass, and using an ATOM commit that predates a model's plugin
support silently falls back to vLLM's native path (which may hit unrelated
kernel limits, e.g. a Triton LDS overflow on gfx950).

To reproduce the official **vllm-atom** performance, pin **both** ATOM and aiter
to the commits the official OOT image ships, and build the wheel from that ATOM
commit:

```bash
# 1. Read the exact commits from the official OOT image (the perf reference):
docker run --rm --entrypoint bash rocm/atom-dev:vllm-latest -lc '
  echo "ATOM:  $(git -C /app/ATOM rev-parse HEAD)";
  echo "aiter: $(git -C /app/aiter-test rev-parse HEAD)"'

# 2. Build the wheel from that ATOM commit:
./scripts/oot_pip/build_atom_wheel.sh --ref <ATOM_COMMIT> --out ./dist

# 3. Install with aiter pinned to the matching commit:
AITER_COMMIT=<AITER_COMMIT> \
  ./scripts/oot_pip/install_atom_into_vllm.sh dist/atom-*.whl
```

Because this installs the **identical** ATOM + aiter the official image bundles,
the compute kernels are byte-identical — only the packaging differs (pip into
the stock upstream image vs the bespoke `rocm/atom-dev:vllm-*` image).

### Verified: DeepSeek-V4-Pro at parity

Measured on 8× MI350X (gfx950) with the upstream `vllm/vllm-openai-rocm:v0.22.0`
image + ATOM `b423f1de` wheel + aiter `ede31656` (the official-image pins) +
`--kv-cache-dtype fp8`, random 1024/1024 TP8 — vs the ATOM-vLLM dashboard
reference (MI355X):

| Concurrency | pip-into-upstream-vLLM (output tok/s) | ATOM-vLLM reference | parity |
|---|---|---|---|
| 4   | 200.7  | 203.7  | 98.5% |
| 32  | 1154.8 | 1183.2 | 97.6% |
| 128 | 3035.8 | 2797.8 | 108.5% |
| 256 | 4505.3 | 4261.6 | 105.7% |

pip-into-upstream-vLLM **matches or exceeds** the official vllm-atom reference at
every concurrency. (V4-Pro requires `--kv-cache-dtype fp8`; the `vllm bench
serve` client on vLLM 0.22.0 needs `--random-range-ratio 0` for fixed 1024/1024,
plus `--tokenizer <snapshot> --tokenizer-mode deepseek_v4 --trust-remote-code`.)

## Supported models (plugin mode)

ATOM overrides ~18 architectures in vLLM's `ModelRegistry` (see
`atom/plugin/vllm/register.py::_VLLM_MODEL_REGISTRY_OVERRIDES`), including:

| HF architecture | Example |
|---|---|
| `Qwen3ForCausalLM` / `Qwen3MoeForCausalLM` / `Qwen3NextForCausalLM` | Qwen3 dense / MoE / Next |
| `GptOssForCausalLM` | GPT-OSS |
| `DeepseekV3ForCausalLM` / `DeepseekV32ForCausalLM` | DeepSeek-V3 / R1 / Kimi-K2-style (MLA+MoE) |
| `DeepseekV4ForCausalLM` | DeepSeek-V4-Pro (CSA + hash-routed FP8/FP4 MoE) |
| `Glm4MoeForCausalLM` / `GlmMoeDsaForCausalLM` | GLM-4-MoE / GLM-5 |
| `Qwen3_5*ForConditionalGeneration`, `KimiK25ForConditionalGeneration`, `MiniMaxM2ForCausalLM` | multimodal / others |

Other architectures fall through to vLLM's native path. Note model-arch support
is **ATOM-commit-dependent** — e.g. `DeepseekV4ForCausalLM` plugin support
(`atom/plugin/vllm/models/deepseek_v4.py`) lands only in recent ATOM; older
commits route V4 to vLLM's native path. This is why building the wheel from the
right ATOM commit matters (see
[Matching versions for performance parity](#matching-versions-for-performance-parity)).

---

## Limitations

This is a PoC. The plugin composes with vLLM by **monkeypatching vLLM
internals** (`ModelRegistry`, `Attention`/`MLAAttention.process_weights_after_loading`,
spec-decode and graph-capture hooks) and there is currently **no `vllm.__version__`
guard**. Practical consequences:

1. **vLLM version coupling.** ATOM's official OOT image pins a specific vLLM
   commit (`0b3ba88f…`, recorded in `docker/Dockerfile` and stamped as a Docker
   `LABEL`). If `rocm/vllm:latest` has drifted far from that commit, the
   monkeypatches may fail or mis-integrate. The install script surfaces a
   warning; for guaranteed results, match the upstream image's vLLM to ATOM's
   target (or pin `rocm/vllm:<tag>` accordingly).
2. **`transformers==5.2.0` hard pin** may conflict with the upstream vLLM
   image's transformers; we force ATOM's. If vLLM features break, that's the
   first thing to check.
3. **AITER version coupling (the main practical gap).** ATOM is tightly coupled
   to a specific aiter commit — not just for symbols (e.g. `topk_gating`, absent
   from the prebuilt `amd-aiter` wheels) but for **correctness and performance**.
   Confirmed on DeepSeek-V4-Pro: `AITER_COMMIT=main` (HEAD) crashed the engine on
   the first forward pass, while the official-image commit (`ede31656`, paired
   with ATOM `b423f1de`) served at full parity. Always pin `AITER_COMMIT` to the
   commit the target ATOM release was built against (read it from the OOT image —
   see [Matching versions for performance parity](#matching-versions-for-performance-parity)).
   The source build also must match the container's torch + ROCm and the
   AITER-expected Triton. This is the strongest argument for ATOM publishing a
   versioned `amd-aiter` wheel pinned alongside each ATOM release.
4. **Not on public PyPI** under the name `atom` — consume the wheel from a file
   or private index.

### To make this production-grade (recommended follow-ups for ATOM)

- Publish a wheel under a free name (e.g. `amd-atom`) so `pip install amd-atom`
  works out of the box.
- Declare an explicit supported **`vllm>=X,<Y`** range and **version-guard the
  monkeypatches** so they adapt or fail loudly across vLLM versions.
- Relax `transformers==5.2.0` to a range overlapping vLLM's requirement.
- Document (or pin) the compatible `amd-aiter` + Triton matrix.
