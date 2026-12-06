# Shared settings for the llama.cpp experiments (E2-E5). Sourced, not run.
LLAMA_TAG=b13024                      # pinned llama.cpp release (Dec 2026) for reproducibility
LLAMA_BIN=${LLAMA_BIN:-third_party/llama.cpp/build/bin}
REPS=${REPS:-5}                       # llama-bench repetitions per test

ncpu() { nproc 2>/dev/null || sysctl -n hw.ncpu; }

# Thread counts to sweep: 1 2 4 6 8 12 16 ... capped at the logical CPU count.
thread_list() {
  local n; n=$(ncpu)
  printf "%s\n" 1 2 4 6 8 12 16 "$n" | awk -v m="$n" '$1<=m' | sort -n | uniq | paste -sd, -
}

# Best decode thread count, chosen by E2's thread sweep (falls back to the CPU count).
best_threads() {
  if [[ -s results/llm_threads.txt ]]; then cat results/llm_threads.txt; else ncpu; fi
}

need_model() {
  if [[ ! -s "$1" ]]; then echo "missing $1 -- run: bash scripts/setup_llama.sh" >&2; exit 1; fi
}

# Run llama-bench and append its CSV rows (header only once) to $OUT.
bench_csv() {  # bench_csv <out.csv> <llama-bench args...>
  local out=$1; shift
  local tmp; tmp=$(mktemp)
  "$LLAMA_BIN/llama-bench" -o csv -r "$REPS" "$@" > "$tmp" 2>/dev/null
  if [[ -s "$out" ]]; then tail -n +2 "$tmp" >> "$out"; else cat "$tmp" > "$out"; fi
  rm -f "$tmp"
}
