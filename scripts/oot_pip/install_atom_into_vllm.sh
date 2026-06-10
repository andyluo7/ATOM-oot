#!/usr/bin/env bash
# Install the ATOM OOT plugin into an ALREADY-RUNNING upstream vLLM ROCm
# environment (e.g. inside the `rocm/vllm:latest` container), so that
# `vllm serve` transparently runs ATOM's optimized model/attention/kernel path.
#
# Run this INSIDE the container (the wheel is built separately by
# build_atom_wheel.sh on the host/CI and mounted/copied in).
#
# What it does, and why (mirrors the surgery in ATOM's official OOT Dockerfile,
# applied in reverse — we start from vLLM instead of from the ATOM base image):
#   1. Sanity-check the env is a ROCm vLLM build.
#   2. Report the running vLLM version/commit vs the commit ATOM targets, and
#      warn on mismatch (the plugin monkeypatches vLLM internals, so a large
#      version gap can break activation).
#   3. Reconcile AITER: ATOM imports symbols (e.g. `topk_gating`) that only exist
#      in a source build of ROCm/aiter. The `amd-aiter` PyPI/image wheels often
#      lack them, so we detect the missing symbol and build aiter from source.
#   4. Install the ATOM wheel, then force transformers==5.2.0 (ATOM's hard pin;
#      the official image strips vLLM's transformers pin so ATOM's wins).
#   5. Verify: vLLM still imports, ATOM entry points are discoverable.
set -euo pipefail

WHEEL="${1:-${ATOM_WHEEL:-}}"
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-transformers==5.2.0}"
ATOM_TARGET_VLLM_COMMIT="${ATOM_TARGET_VLLM_COMMIT:-}"  # optional, for the compat check
# AITER reconciliation knobs:
AITER_REPO="${AITER_REPO:-https://github.com/ROCm/aiter.git}"
AITER_COMMIT="${AITER_COMMIT:-main}"           # ATOM tracks aiter main; pin per recipe if needed
AITER_GPU_ARCHS="${AITER_GPU_ARCHS:-gfx942;gfx950}"
AITER_PREBUILD_KERNELS="${AITER_PREBUILD_KERNELS:-0}"  # 1 = precompile kernels at install (slow)
# Symbols ATOM imports from aiter that gate the source-build decision:
AITER_REQUIRED_SYMBOLS="${AITER_REQUIRED_SYMBOLS:-topk_gating}"
PYTHON="${PYTHON:-python3}"

if [ -z "$WHEEL" ] || [ ! -f "$WHEEL" ]; then
  echo "usage: $0 <path-to-atom-*.whl>   (or set ATOM_WHEEL)" >&2
  exit 2
fi

echo "==> [1/5] Environment sanity check"
"$PYTHON" - <<'PY'
import importlib.util, sys
try:
    import torch
except Exception as e:
    sys.exit(f"FAIL: torch not importable: {e}")
hip = getattr(torch.version, "hip", None)
print(f"torch={torch.__version__}  torch.version.hip={hip}  torch.version.cuda={torch.version.cuda}")
if hip is None:
    sys.exit("FAIL: this is not a ROCm torch build (torch.version.hip is None). "
             "Run inside a rocm/vllm container.")
if importlib.util.find_spec("vllm") is None:
    sys.exit("FAIL: vllm not installed in this environment.")
print("OK: ROCm torch + vllm present")
PY

echo "==> [2/5] vLLM version / ATOM-target compatibility"
"$PYTHON" - "$ATOM_TARGET_VLLM_COMMIT" <<'PY'
import sys
import vllm
ver = getattr(vllm, "__version__", "unknown")
commit = getattr(vllm, "__commit__", None) or getattr(getattr(vllm, "version", object()), "__commit__", None)
print(f"vLLM version: {ver}   commit: {commit}")
target = sys.argv[1] if len(sys.argv) > 1 else ""
if target:
    print(f"ATOM OOT targets vLLM commit: {target}")
    if commit and not str(commit).startswith(target[:12]):
        print("WARN: running vLLM commit differs from ATOM's targeted commit. "
              "The plugin patches vLLM internals; if activation fails, align the "
              "vLLM version to ATOM's target (or use the official rocm/atom-dev:vllm-* image).")
PY

echo "==> [3/5] Reconcile AITER (ensure ATOM's required symbols exist)"
# ATOM imports symbols from aiter that only exist in a source build of
# ROCm/aiter (the image's amd-aiter wheel, e.g. 0.1.13, lacks `topk_gating`).
# Check for them; if any are missing, build aiter from source at AITER_COMMIT.
aiter_ok() {
  "$PYTHON" - "$AITER_REQUIRED_SYMBOLS" <<'PY' 2>/dev/null
import sys
try:
    import aiter
except Exception:
    sys.exit(1)
missing = [s for s in sys.argv[1].split(",") if s and not hasattr(aiter, s.strip())]
if missing:
    print("missing aiter symbols:", ",".join(missing))
    sys.exit(1)
print("aiter has required symbols:", sys.argv[1])
sys.exit(0)
PY
}

if aiter_ok; then
  echo "    existing aiter already satisfies ATOM ($(${PYTHON} -c 'import aiter;print(getattr(aiter,"__version__","?"))'))."
else
  echo "    existing aiter missing required symbols -> building ROCm/aiter from source"
  echo "    (repo=$AITER_REPO commit=$AITER_COMMIT archs=$AITER_GPU_ARCHS prebuild=$AITER_PREBUILD_KERNELS)"
  # Drop the wheel so the source build is the importable 'aiter'.
  "$PYTHON" -m pip uninstall -y amd-aiter aiter >/dev/null 2>&1 || true
  AITER_SRC="${AITER_SRC:-/opt/aiter-src}"
  if [ ! -d "$AITER_SRC/.git" ]; then
    git clone "$AITER_REPO" "$AITER_SRC"
  fi
  ( cd "$AITER_SRC" \
    && git fetch --all --tags --quiet || true \
    && git checkout "$AITER_COMMIT" \
    && git submodule sync && git submodule update --init --recursive \
    && "$PYTHON" -m pip install -r requirements.txt \
    && PREBUILD_KERNELS="$AITER_PREBUILD_KERNELS" GPU_ARCHS="$AITER_GPU_ARCHS" \
       "$PYTHON" setup.py develop )
  aiter_ok || { echo "FAIL: aiter still missing required symbols after source build"; exit 1; }
fi

echo "==> [4/5] Install ATOM wheel + pin transformers"
# Install ATOM without letting it disturb the carefully-built vLLM/torch stack;
# bring its pure-Python deps, then force ATOM's transformers pin explicitly.
"$PYTHON" -m pip install --no-cache-dir "$WHEEL"
"$PYTHON" -m pip install --no-cache-dir "$TRANSFORMERS_SPEC"

echo "==> [5/5] Verify install + plugin discovery"
"$PYTHON" - <<'PY'
import sys
from importlib.metadata import entry_points, version

# ATOM importable?
import atom
print(f"atom version: {version('atom')}")

# Entry points discoverable by vLLM's plugin loader?
def grp(name):
    eps = entry_points()
    try:
        return list(eps.select(group=name))      # py3.10+
    except AttributeError:
        return list(eps.get(name, []))
plat = grp("vllm.platform_plugins")
genl = grp("vllm.general_plugins")
print("vllm.platform_plugins:", [(e.name, e.value) for e in plat])
print("vllm.general_plugins :", [(e.name, e.value) for e in genl])
assert any(e.name == "atom" for e in plat), "FAIL: atom platform plugin not registered"
assert any("atom" in e.name for e in genl), "FAIL: atom model registry plugin not registered"

# vLLM still imports cleanly alongside ATOM?
import vllm  # noqa: F401
print("OK: vLLM imports with ATOM installed")
print("OK: ATOM OOT plugin is installed and discoverable.")
print("Next: `vllm serve <model> ...` — look for 'Use atom attention backend' in logs.")
print("     Set ATOM_DISABLE_VLLM_PLUGIN=1 to fall back to pure vLLM.")
PY

echo "==> Done."
