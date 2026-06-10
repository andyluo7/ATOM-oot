#!/usr/bin/env bash
# Build a pip-installable ATOM wheel for the vLLM out-of-tree (OOT) plugin use case.
#
# ATOM is pure-Python for the vLLM-plugin path: all GPU kernels come from the
# separate `amd-aiter` package, and the only optional native component (the Rust
# `atomesh` mesh server, gated by ATOM_MESH_BUILD=1) is NOT on the plugin path.
# So this wheel builds on any OS/arch with just Python — no ROCm, GPU, or Rust.
#
# The resulting `atom-<ver>-py3-none-any.whl` carries the vLLM entry points
#   [vllm.platform_plugins]  atom               = atom.plugin.vllm.register:register_platform
#   [vllm.general_plugins]   atom_model_registry = atom.plugin.vllm.register:register_model
# which let vLLM auto-discover and activate ATOM when both are installed together.
set -euo pipefail

# ---- config (override via env or flags) -------------------------------------
ATOM_REPO="${ATOM_REPO:-https://github.com/ROCm/ATOM.git}"
ATOM_REF="${ATOM_REF:-main}"
ATOM_SRC="${ATOM_SRC:-}"                       # use an existing checkout instead of cloning
OUT_DIR="${OUT_DIR:-$(pwd)/dist}"
ATOM_VERSION="${ATOM_VERSION:-}"              # pin the wheel version; else derive from git/scm

usage() { grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0; }
while [ $# -gt 0 ]; do case "$1" in
  --repo) ATOM_REPO="$2"; shift 2;;
  --ref) ATOM_REF="$2"; shift 2;;
  --src) ATOM_SRC="$2"; shift 2;;
  --out) OUT_DIR="$2"; shift 2;;
  --version) ATOM_VERSION="$2"; shift 2;;
  -h|--help) usage;;
  *) echo "unknown arg: $1" >&2; exit 2;;
esac; done

PYTHON="${PYTHON:-python3}"
mkdir -p "$OUT_DIR"

# ---- obtain source ----------------------------------------------------------
WORK=""
cleanup() { [ -n "$WORK" ] && rm -rf "$WORK"; }
trap cleanup EXIT

if [ -z "$ATOM_SRC" ]; then
  WORK="$(mktemp -d)"
  echo ">> cloning $ATOM_REPO @ $ATOM_REF"
  # Full clone (not --depth 1) so setuptools_scm can derive a version from tags.
  git clone "$ATOM_REPO" "$WORK/ATOM"
  git -C "$WORK/ATOM" checkout "$ATOM_REF"
  ATOM_SRC="$WORK/ATOM"
fi
echo ">> ATOM source: $ATOM_SRC"
echo ">> ATOM commit: $(git -C "$ATOM_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"

# Record the vLLM commit ATOM's official OOT image targets, for the install step.
VLLM_COMMIT="$(grep -oE 'VLLM_COMMIT="?[0-9a-f]{40}' "$ATOM_SRC/docker/Dockerfile" 2>/dev/null | grep -oE '[0-9a-f]{40}' | head -1 || true)"
[ -n "$VLLM_COMMIT" ] && echo ">> ATOM targets vLLM commit: $VLLM_COMMIT"

# ---- build env --------------------------------------------------------------
BUILD_VENV="$(mktemp -d)/venv"
"$PYTHON" -m venv "$BUILD_VENV"
# shellcheck disable=SC1091
"$BUILD_VENV/bin/pip" install -q --upgrade pip build wheel setuptools "setuptools_scm[toml]>=6.2"

# ---- build (mesh OFF: pure-Python wheel) ------------------------------------
export ATOM_MESH_BUILD=0
SCM_ENV=()
if [ -n "$ATOM_VERSION" ]; then
  SCM_ENV=(SETUPTOOLS_SCM_PRETEND_VERSION="$ATOM_VERSION")
  echo ">> pinning wheel version to $ATOM_VERSION"
fi

echo ">> building wheel ..."
( cd "$ATOM_SRC" && env "${SCM_ENV[@]}" ATOM_MESH_BUILD=0 \
    "$BUILD_VENV/bin/python" -m build --wheel --no-isolation --outdir "$OUT_DIR" )

WHEEL="$(ls -t "$OUT_DIR"/atom-*.whl | head -1)"
echo ">> built: $WHEEL"

# ---- verify the wheel carries the vLLM plugin entry points ------------------
"$BUILD_VENV/bin/python" - "$WHEEL" <<'PY'
import sys, zipfile
whl = sys.argv[1]
z = zipfile.ZipFile(whl)
ep_name = next((n for n in z.namelist() if n.endswith("entry_points.txt")), None)
assert ep_name, "FAIL: no entry_points.txt in wheel"
ep = z.read(ep_name).decode()
for grp in ("vllm.platform_plugins", "vllm.general_plugins"):
    assert grp in ep, f"FAIL: missing entry-point group {grp}"
assert any("plugin/vllm/register.py" in n for n in z.namelist()), "FAIL: plugin module missing"
print("OK: wheel exposes vLLM platform + general plugin entry points")
print(ep.strip())
PY

echo ">> done. wheel at: $WHEEL"
