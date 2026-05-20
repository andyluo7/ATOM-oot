#!/usr/bin/env bash
set -euo pipefail

LMMS_EVAL_REF="${LMMS_EVAL_REF:-4510f3e9c04be1952b71caea331822e6ddf73d2f}"
LMMS_EVAL_PACKAGE="${LMMS_EVAL_PACKAGE:-git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git@${LMMS_EVAL_REF}}"

snapshot_protected_versions() {
  python3 - <<'PY'
import importlib.metadata as md

for name in ("torch", "torchvision", "torchaudio", "transformers", "vllm"):
    try:
        version = md.version(name)
    except md.PackageNotFoundError:
        version = "<not-installed>"
    print(f"{name}=={version}")
PY
}

before="$(mktemp)"
after="$(mktemp)"
trap 'rm -f "${before}" "${after}"' EXIT

echo "=== Protected package versions before lmms-eval install ==="
snapshot_protected_versions | tee "${before}"

echo "=== Installing lmms-eval with --no-deps ==="
echo "LMMS_EVAL_PACKAGE=${LMMS_EVAL_PACKAGE}"
python3 -m pip install --no-deps --force-reinstall "${LMMS_EVAL_PACKAGE}"

# Install only lmms-eval runtime dependencies that are safe to add without
# letting pip resolve/upgrade the ROCm torch stack. Keep torch, torchvision,
# torchaudio, transformers, vllm, numpy, and triton out of this list.
echo "=== Installing lmms-eval helper packages with --no-deps ==="
python3 -m pip install --no-deps \
  "accelerate>=0.29.1" \
  "av<16.0.0" \
  "datasets>=2.19.0" \
  "evaluate>=0.4.0" \
  "jsonlines" \
  "aiohttp" \
  "numexpr" \
  "peft>=0.2.0" \
  "pybind11>=2.6.2" \
  "pytablewriter" \
  "sacrebleu>=1.5.0" \
  "scikit-learn>=0.24.1" \
  "timm" \
  "einops" \
  "ftfy" \
  "openai" \
  "opencv-python-headless" \
  "hf-transfer" \
  "nltk" \
  "sentencepiece" \
  "yt-dlp" \
  "pycocoevalcap" \
  "tqdm-multiprocess" \
  "transformers-stream-generator" \
  "zstandard" \
  "pillow" \
  "pyyaml" \
  "sympy" \
  "latex2sympy2" \
  "mpmath" \
  "Jinja2" \
  "openpyxl" \
  "loguru" \
  "math-verify" \
  "wandb==0.25.0" \
  "tiktoken" \
  "pydantic" \
  "packaging" \
  "pre-commit" \
  "zss" \
  "protobuf" \
  "python-dotenv" \
  "qwen-vl-utils>=0.0.14" \
  "decord"

echo "=== Protected package versions after lmms-eval install ==="
snapshot_protected_versions | tee "${after}"

if ! diff -u "${before}" "${after}"; then
  echo "ERROR: lmms-eval installation changed protected package versions." >&2
  exit 1
fi

echo "lmms-eval install verified: protected package versions are unchanged."
