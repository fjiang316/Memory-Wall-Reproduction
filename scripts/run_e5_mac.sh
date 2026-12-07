#!/usr/bin/env bash
# E5 (H4) on Apple Silicon: performance cores vs. efficiency cores.
#
# macOS has no API to pin a thread to a core. It places threads by QoS class:
#   * default QoS      -> scheduler prefers the P-cores (E-cores only when P are busy)
#   * background QoS   -> clamped to the E-cores
# so `taskpolicy -c background` runs a whole process on the E-cluster only. We use
# 1/2/4 threads per cluster (4 = whole cluster) and 8 threads on both clusters.
#
#   a) memory bandwidth per cluster (membw dram)     -> results/e5_membw.csv
#   b) llama.cpp decode tg128 + prefill pp512        -> results/e5_cores.csv
#
# Usage: bash scripts/run_e5_mac.sh [--quick]        (~15 min; plugged in, apps closed)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/llm_common.sh
[[ "$(uname)" == "Darwin" ]] || { echo "macOS only; on Windows use scripts/run_e5.ps1"; exit 1; }

MODEL=models/qwen2.5-1.5b-Q4_0.gguf; NGEN=128; NPP=512; DRAM_MB=256; TRIALS=7
if [[ "${1:-}" == "--quick" ]]; then
  MODEL=models/qwen2.5-0.5b-Q4_0.gguf; NGEN=32; NPP=128; REPS=2; DRAM_MB=64; TRIALS=3
fi
need_model "$MODEL"
[[ -x build/membw ]] || { echo "run scripts/run_e0.sh first (builds build/membw)"; exit 1; }

# name | taskpolicy prefix | threads
CONFIGS=(
  "P-cores, 1 thread||1"
  "P-cores, 2 threads||2"
  "P-cores, 4 threads||4"
  "E-cores, 1 thread|taskpolicy -c background|1"
  "E-cores, 2 threads|taskpolicy -c background|2"
  "E-cores, 4 threads|taskpolicy -c background|4"
  "All 8 cores||8"
)

echo "== E5a: DRAM read bandwidth per core set"
out=results/e5_membw.csv
echo "config,threads,best_GBps,median_GBps" > "$out"
for c in "${CONFIGS[@]}"; do
  IFS='|' read -r name pol t <<< "$c"
  # shellcheck disable=SC2086
  row=$(OMP_NUM_THREADS=$t $pol ./build/membw dram "$DRAM_MB" "$TRIALS" | grep '^dram,read')
  IFS=',' read -r _ _ _ _ best med _ _ <<< "$row"
  echo "\"$name\",$t,$best,$med" >> "$out"
  printf "   %-22s %6.1f GB/s\n" "$name" "$best"
done

echo "== E5b: llama.cpp decode + prefill per core set ($(basename "$MODEL"))"
out=results/e5_cores.csv
rm -f "$out"
for c in "${CONFIGS[@]}"; do
  IFS='|' read -r name pol t <<< "$c"
  tmp=$(mktemp)
  # shellcheck disable=SC2086
  with_timeout "$LLAMA_TIMEOUT" $pol "$LLAMA_BIN/llama-bench" -m "$MODEL" -t "$t" -r "$REPS" -p 0 -n "$NGEN" -o csv > "$tmp" 2>/dev/null || true
  # shellcheck disable=SC2086
  { with_timeout "$LLAMA_TIMEOUT" $pol "$LLAMA_BIN/llama-bench" -m "$MODEL" -t "$t" -r "$REPS" -p "$NPP" -n 0 -o csv 2>/dev/null || true; } | tail -n +2 >> "$tmp"
  [[ -s "$tmp" ]] || { echo "   !! no result for $name"; rm -f "$tmp"; continue; }
  python3 - "$tmp" "$out" "$name" "$t" <<'EOF'
import sys, os, pandas as pd
tmp, out, name, t = sys.argv[1:]
d = pd.read_csv(tmp)
d["config"], d["n_logical"] = name, int(t)
d.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
for _, r in d.iterrows():
    kind = "decode" if r.n_gen > 0 else "prefill"
    print(f"   {name:22s} {kind:8s} {r.avg_ts:8.1f} tok/s")
EOF
  rm -f "$tmp"
done
echo "== done. Next: python3 analysis/llm_plot.py"
