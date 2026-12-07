#!/usr/bin/env bash
# E2 + E3 + E4 with llama.cpp (run scripts/setup_llama.sh once first).
#
#   E2 (H1)  decode speed vs. the bandwidth model  tokens/s ~= DRAM GB/s / model GB
#            a) thread sweep, Qwen2.5-1.5B Q4_0           -> results/e2_threads.csv
#            b) every model x format, tg128 at best threads -> results/e2_models.csv
#   E3 (H2)  quantization: F32/F16/Q8_0/Q4_0/Q4_K_M, decode (tg128) and prefill (pp512)
#                                                          -> results/e3_quant.csv
#   E4 (H3)  batch size: llama-batched-bench, 1..64 parallel sequences (decode),
#            and prefill with micro-batch 1..512 tokens   -> results/e4_batched.jsonl,
#                                                             results/e4_ubatch.csv
# Then: python3 analysis/llm_plot.py
#
# Usage: bash scripts/run_llm.sh [--quick] [e2] [e3] [e4]     (no experiment names = all)
#   --quick   0.5B model only, 2 repetitions (smoke test, not for the report)
# Full run: roughly 30-45 min on the i7-1260P. Plugged in, Best performance, apps closed.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/llm_common.sh
mkdir -p results

QUICK=0; WANT=()
for a in "$@"; do
  case "$a" in
    --quick) QUICK=1 ;;
    e2|e3|e4) WANT+=("$a") ;;
    *) echo "unknown option $a"; exit 1 ;;
  esac
done
[[ -n "${WANT[*]+x}" ]] || WANT=(e2 e3 e4)
want() { [[ " ${WANT[*]} " == *" $1 "* ]]; }

if (( QUICK )); then
  REPS=2; MAIN=models/qwen2.5-0.5b-Q4_0.gguf; SIZES=(0.5b); NGEN=32; NPROMPT=128
else
  MAIN=models/qwen2.5-1.5b-Q4_0.gguf; SIZES=(0.5b 1.5b 3b); NGEN=128; NPROMPT=512
fi
need_model "$MAIN"
"$LLAMA_BIN/llama-bench" --version 2>&1 | head -1

# ------------------------------------------------------------------ E2
if want e2; then
  echo "== E2a: decode thread sweep ($(basename "$MAIN")), threads $(thread_list)"
  rm -f results/e2_threads.csv
  bench_csv results/e2_threads.csv -m "$MAIN" -p 0 -n "$NGEN" -t "$(thread_list)"
  # pick the thread count with the highest decode tokens/s
  python3 - <<'EOF'
import pandas as pd
d = pd.read_csv("results/e2_threads.csv")
best = int(d.loc[d.avg_ts.idxmax(), "n_threads"])
open("results/llm_threads.txt", "w").write(f"{best}\n")
for _, r in d.iterrows():
    print(f"   t={int(r.n_threads):3d}  {r.avg_ts:7.1f} tok/s")
print(f"   best decode threads: {best}")
EOF

  T=$(best_threads)
  echo "== E2b: decode speed for every model and format (t=$T)"
  rm -f results/e2_models.csv
  for s in "${SIZES[@]}"; do
    for f in F16 Q8_0 Q4_0; do
      m=models/qwen2.5-$s-$f.gguf
      [[ -s "$m" ]] || { echo "   skip $m (not downloaded)"; continue; }
      echo "   $m"
      bench_csv results/e2_models.csv -m "$m" -p 0 -n "$NGEN" -t "$T"
    done
  done
fi

# ------------------------------------------------------------------ E3
if want e3; then
  T=$(best_threads)
  echo "== E3: quantization sweep, decode tg$NGEN + prefill pp$NPROMPT (t=$T)"
  rm -f results/e3_quant.csv
  for s in "${SIZES[@]}"; do
    [[ "$s" == 3b ]] && continue   # 3B only has Q8_0/Q4_0; E2 covers it
    for f in F32 F16 Q8_0 Q4_0 Q4_K_M; do
      m=models/qwen2.5-$s-$f.gguf
      [[ -s "$m" ]] || { echo "   skip $m"; continue; }
      echo "   $m"
      # prefill is compute-heavy: use all logical CPUs for it
      bench_csv results/e3_quant.csv -m "$m" -p 0 -n "$NGEN" -t "$T"
      bench_csv results/e3_quant.csv -m "$m" -p "$NPROMPT" -n 0 -t "$(ncpu)"
    done
  done
fi

# ------------------------------------------------------------------ E4
if want e4; then
  T=$(best_threads)
  NPL=1,2,4,8,16,32,64; UB=1,2,4,8,16,32,64,128,256,512
  (( QUICK )) && { NPL=1,4,16; UB=1,16,128; }
  echo "== E4a: batched decode, $NPL parallel sequences (t=$(ncpu))"
  rm -f results/e4_batched.jsonl
  for f in Q4_0 F16; do
    m=${MAIN/Q4_0/$f}
    [[ -s "$m" ]] || continue
    echo "   $m"
    { with_timeout "$LLAMA_TIMEOUT" "$LLAMA_BIN/llama-batched-bench" -m "$m" -c 16384 -b 2048 -ub 512 -npp 128 -ntg "$NGEN" \
        -npl "$NPL" -t "$(ncpu)" --output-format jsonl 2>/dev/null || true; } \
      | { grep '^{' || true; } | python3 -c "
import sys, json
for line in sys.stdin:
    r = json.loads(line); r['model'] = '$(basename "$m")'; print(json.dumps(r))
" >> results/e4_batched.jsonl
  done
  echo "== E4b: prefill throughput vs micro-batch size $UB"
  rm -f results/e4_ubatch.csv
  for f in Q4_0 F16; do
    m=${MAIN/Q4_0/$f}
    [[ -s "$m" ]] || continue
    echo "   $m"
    for ub in ${UB//,/ }; do   # one call per size, so a timeout loses one point only
      bench_csv results/e4_ubatch.csv -m "$m" -p "$NPROMPT" -n 0 -b "$NPROMPT" -ub "$ub" -t "$(ncpu)"
    done
  done
fi

echo "== done. Next: python3 analysis/llm_plot.py"
