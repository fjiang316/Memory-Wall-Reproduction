#!/usr/bin/env bash
# E0: machine characterization for the roofline.
#   1. DRAM bandwidth vs thread count      -> results/e0_membw_dram.csv
#   2. working-set sweep (cache levels)    -> results/e0_membw_sweep.csv
#   3. peak GFLOP/s (matrix multiply)      -> results/e0_flops.csv
#
# Usage: bash scripts/run_e0.sh [--quick]
#   --quick  small sizes for a smoke test (not for the report)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build results

QUICK=0
[[ "${1:-}" == "--quick" ]] && QUICK=1

NPROC=$(nproc)
THREADS=(1 2 4 8 "$NPROC")
# de-duplicate and drop counts above nproc
THREADS=($(printf "%s\n" "${THREADS[@]}" | awk -v m="$NPROC" '$1<=m' | sort -n | uniq))

if (( QUICK )); then
  DRAM_MB=64; SWEEP_MAX_KB=65536; TRIALS=3; FLOP_SIZES="1024"
else
  DRAM_MB=512; SWEEP_MAX_KB=1048576; TRIALS=7; FLOP_SIZES="2048 4096"
fi

echo "== building membw"
gcc -O3 -march=native -fopenmp -o build/membw bench/membw.c

export OMP_PROC_BIND=close OMP_PLACES=threads

echo "== DRAM bandwidth (arrays of ${DRAM_MB} MB), threads: ${THREADS[*]}"
out=results/e0_membw_dram.csv
first=1
for t in "${THREADS[@]}"; do
  if (( first )); then
    OMP_NUM_THREADS=$t ./build/membw dram "$DRAM_MB" "$TRIALS" > "$out"; first=0
  else
    OMP_NUM_THREADS=$t ./build/membw dram "$DRAM_MB" "$TRIALS" | tail -n +2 >> "$out"
  fi
  tail -n 2 "$out"
done

echo "== working-set sweep (16 KB .. ${SWEEP_MAX_KB} KB), 1 thread and ${NPROC} threads"
out=results/e0_membw_sweep.csv
OMP_NUM_THREADS=1 ./build/membw sweep 16 "$SWEEP_MAX_KB" 5 > "$out"
OMP_NUM_THREADS=$NPROC ./build/membw sweep 16 "$SWEEP_MAX_KB" 5 | tail -n +2 >> "$out"
echo "   $(($(wc -l < "$out") - 1)) rows"

echo "== peak GFLOP/s, threads: ${THREADS[*]}"
rm -f results/e0_flops.csv
for t in "${THREADS[@]}"; do
  python3 bench/peak_flops.py --threads "$t" --sizes $FLOP_SIZES --trials 5 --out results/e0_flops.csv
done

echo "== done. Next: python3 analysis/roofline.py"
