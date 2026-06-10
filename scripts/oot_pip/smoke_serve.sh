#!/usr/bin/env bash
# Smoke-test the ATOM OOT plugin: launch `vllm serve` on a supported model,
# confirm ATOM activated (log markers), and that a completion works.
# Run inside the container after install_atom_into_vllm.sh.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"               # small supported arch (Qwen3ForCausalLM)
PORT="${PORT:-8000}"
TP="${TP:-1}"
EXTRA_ARGS="${EXTRA_ARGS:---max-model-len 4096 --gpu-memory-utilization 0.85}"
OUT_DIR="${OUT_DIR:-$(pwd)/atom_smoke_$(date -u +%Y%m%d_%H%M%S)}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT_DIR"
SERVER_LOG="$OUT_DIR/server.log"
echo ">> model=$MODEL tp=$TP port=$PORT out=$OUT_DIR"

SERVER_PID=""
cleanup() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
  sleep 3
  [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo ">> launching vllm serve ..."
# shellcheck disable=SC2086
vllm serve "$MODEL" --host 0.0.0.0 --port "$PORT" --tensor-parallel-size "$TP" \
  --trust-remote-code $EXTRA_ARGS >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

echo ">> waiting for /health (timeout ${READY_TIMEOUT}s) ..."
deadline=$(( $(date +%s) + READY_TIMEOUT ))
until curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "FAIL: server exited during startup. Tail:"; tail -50 "$SERVER_LOG"; exit 1
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "FAIL: server not ready in ${READY_TIMEOUT}s. Tail:"; tail -50 "$SERVER_LOG"; exit 1
  fi
  sleep 3
done
echo ">> server ready."

echo ">> checking ATOM activation markers in log ..."
if grep -qiE "Use atom attention backend|Register model .* to vLLM with atom" "$SERVER_LOG"; then
  echo "OK: ATOM plugin activated."
  grep -iE "atom" "$SERVER_LOG" | grep -iE "register model|atom attention backend" | head -5
else
  echo "FAIL: no ATOM activation markers found in server log. Tail:"; tail -40 "$SERVER_LOG"; exit 1
fi

echo ">> issuing a completion ..."
RESP="$(curl -fsS "http://127.0.0.1:${PORT}/v1/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}")"
echo "$RESP" | tee "$OUT_DIR/completion.json"
echo
TEXT="$("$PYTHON" -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['text'])" <<<"$RESP" 2>/dev/null || true)"
if [ -n "$TEXT" ]; then
  echo "OK: completion returned text: ${TEXT}"
  echo ">> SMOKE PASS"
else
  echo "FAIL: no completion text returned"; exit 1
fi
