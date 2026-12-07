#!/usr/bin/env bash
# E1: reproduce Figure 3 (BERT-Base / BERT-Large / GPT-2 on the CPU).
#   1. check our analytic FLOP counts against PyTorch's FLOP counter
#   2. latency runs: int8 + fp32, L = 128, 256, 512 (+1024 for GPT-2), 5 trials each
#   3. figures + summary tables
#
# Usage: bash scripts/run_e1.sh [--quick] [--random-init]
#   --quick        tiny lengths, 2 trials (smoke test only, ~1 min)
#   --random-init  don't download weights (same shapes, same timings)
# Full run: roughly 15-30 minutes on the i7-1260P. Keep the laptop plugged in.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

QUICK=(); RAND=()
for a in "$@"; do
  case "$a" in
    --quick) QUICK=(--quick) ;;
    --random-init) RAND=(--random-init) ;;
    *) echo "unknown option $a"; exit 1 ;;
  esac
done

echo "== FLOP-count check"
python3 bench/e1_fig3.py --check-flops ${RAND[@]+"${RAND[@]}"} | tee results/e1_flop_check.txt

echo "== latency runs"
rm -f results/e1_latency.csv
# one process per (model, precision): a crash (e.g. out of memory) loses only that
# combination, and it is retried once
for m in bert-base bert-large gpt2; do
  for prec in int8 fp32; do
    for try in 1 2; do
      if python3 bench/e1_fig3.py --models "$m" --precisions "$prec" \
           ${QUICK[@]+"${QUICK[@]}"} ${RAND[@]+"${RAND[@]}"}; then break; fi
      echo "!! $m $prec failed (try $try)"
    done
  done
done

echo "== figures"
python3 analysis/e1_plot.py --precision int8
python3 analysis/e1_plot.py --precision fp32
echo "== done: results/figures/e1_fig3_int8.png, e1_fig3_fp32.png"
