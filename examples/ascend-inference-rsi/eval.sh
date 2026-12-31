#!/usr/bin/env bash
# Fixed evaluation harness for the Ascend inference RSI run.
# Usage: eval.sh <tag>
# Prints one JSON line: status, throughput, TPOT and the accuracy gate.
set -uo pipefail

TAG=${1:-run}
ROOT=/opt/ascend-rsi
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1
export MODEL=/opt/models/Qwen3.8-27B-w8a8
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/$TAG.log"

pkill -f "vllm serve.*--port 8000" 2>/dev/null || true
sleep 3

nohup /opt/miniconda3/envs/ascend/bin/vllm serve "$MODEL" \
  --host 0.0.0.0 --port 8000 --served-model-name qwen3.8-27b \
  --max-model-len 32768 --max-num-seqs 32 --quantization ascend \
  --data-parallel-size 2 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' \
  --additional-config '{"rejection_sampler_config":{"enable_block_verify":true}}' \
  > "$LOG" 2>&1 &

READY=0
for i in $(seq 1 120); do
  if grep -q "Application startup complete" "$LOG"; then READY=1; break; fi
  if grep -qE "Engine core initialization failed|RuntimeError|ModuleNotFoundError" "$LOG"; then break; fi
  sleep 5
done
if [ "$READY" != "1" ]; then
  echo "{\"status\":\"crash\",\"tag\":\"$TAG\"}"
  exit 0
fi

for r in 1 2 3; do
  NUM_PROMPTS=32 MAX_CONCURRENCY=32 /root/rsi/bench.sh "$ROOT/logs/$TAG-bench-$r.json" \
    > "$ROOT/logs/$TAG-bench-$r.log" 2>&1
done

/opt/miniconda3/envs/ascend/bin/python /root/rsi/accuracy.py --save "$ROOT/logs/$TAG-acc.json" \
  > "$ROOT/logs/$TAG-acc.log" 2>&1
ACC=$(/opt/miniconda3/envs/ascend/bin/python -c \
  "import json; print(json.load(open('$ROOT/logs/$TAG-acc.json'))['summary']['correct'])" 2>/dev/null || echo 0)

/opt/miniconda3/envs/ascend/bin/python - "$TAG" "$ROOT" "$ACC" <<'PY'
import glob, json, statistics, sys

tag, root, acc = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = []
for path in sorted(glob.glob(f"{root}/logs/{tag}-bench-*.json")):
    try:
        rows.append(json.load(open(path)))
    except Exception:
        pass
if not rows:
    print(json.dumps({"status": "crash", "tag": tag}))
    raise SystemExit
print(json.dumps({
    "status": "ok" if acc == 20 else "accuracy_fail",
    "tag": tag,
    "throughput_tok_s": round(statistics.median([r["output_throughput"] for r in rows]), 3),
    "mean_tpot_ms": round(statistics.median([r["mean_tpot_ms"] for r in rows]), 3),
    "accuracy": acc,
    "runs": len(rows),
}))
PY
