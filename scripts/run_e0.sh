#!/usr/bin/env bash
# E0: machine characterization for the roofline.
#   1. DRAM bandwidth vs thread count      -> results/e0_membw_dram.csv
#   2. working-set sweep (cache levels)    -> results/e0_membw_sweep.csv
#   3. peak GFLOP/s: BLAS matrix multiply + core SIMD FMA peak -> results/e0_flops.csv
# Works on Linux (gcc) and macOS (Apple clang + Homebrew libomp: brew install libomp).
#
# Usage: bash scripts/run_e0.sh [--quick]
#   --quick  small sizes for a smoke test (not for the report)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build results

QUICK=0
[[ "${1:-}" == "--quick" ]] && QUICK=1

NPROC=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
THREADS=(1 2 4 8 "$NPROC")
# de-duplicate and drop counts above nproc
THREADS=($(printf "%s\n" "${THREADS[@]}" | awk -v m="$NPROC" '$1<=m' | sort -n | uniq))

if (( QUICK )); then
  DRAM_MB=64; SWEEP_MAX_KB=65536; TRIALS=3; FLOP_SIZES="1024"
else
  DRAM_MB=512; SWEEP_MAX_KB=1048576; TRIALS=7; FLOP_SIZES="2048 4096"
fi

if [[ "$(uname)" == "Darwin" ]]; then
  OMP=/opt/homebrew/opt/libomp
  CC=(clang -O3 -mcpu=native -Xpreprocessor -fopenmp -I$OMP/include -L$OMP/lib -lomp)
  # 8 GB machine: cap the sweep at 512 MB (still >30x the largest cache)
  (( QUICK )) || SWEEP_MAX_KB=524288
else
  CC=(gcc -O3 -march=native -fopenmp)
fi
echo "== building membw, peak_simd"
"${CC[@]}" -o build/membw bench/membw.c
"${CC[@]}" -o build/peak_simd bench/peak_simd.c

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
  python3 bench/peak_flops.py --threads "$t" --sizes $FLOP_SIZES --trials 5 --out results/e0_flops.csv \
      --label blas
  OMP_NUM_THREADS=$t ./build/peak_simd 2 >> results/e0_flops.csv
  tail -n 1 results/e0_flops.csv
done

echo "== done. Next: python3 analysis/roofline.py"
