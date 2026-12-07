#!/usr/bin/env bash
# Run every experiment (E0-E5) on the Apple M1 in one go, then all analysis + the report.
# Prerequisites (once): brew install libomp cmake; python3 -m venv cse240a;
#   cse240a/bin/pip install torch -r requirements.txt; bash scripts/setup_llama.sh
#
#   bash scripts/run_all_mac.sh            # ~2-3 h. Plugged in, all other apps closed.
#   bash scripts/run_all_mac.sh --quick    # smoke test of the whole chain (~15 min)
#
# caffeinate keeps the Mac awake (display may sleep). Log: results/run_log.txt
set -uo pipefail
cd "$(dirname "$0")/.."
[[ -d cse240a ]] && source cse240a/bin/activate
Q=(); [[ "${1:-}" == "--quick" ]] && Q=(--quick)
LOG=results/run_log.txt
mkdir -p results

step() {  # step <name> <command...>: run, log, keep going on failure
  local name=$1; shift
  echo "==== [$(date '+%H:%M:%S')] $name" | tee -a "$LOG"
  if ! "$@" 2>&1 | tee -a "$LOG"; then echo "!!!! $name FAILED" | tee -a "$LOG"; fi
  sleep 30   # let the chip cool down between experiments
}

echo "#### run_all_mac.sh ${Q[*]+${Q[*]}} started $(date)" | tee -a "$LOG"
pmset -g batt | head -2 | tee -a "$LOG"

# ---- preflight: the 8 GB M1 must not be swapping, or every number measures the SSD.
SWAP_MB=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1)
FREE_PCT=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {print $2+0}')
{ echo "preflight: swap used ${SWAP_MB} MB, memory free ${FREE_PCT}%, load $(sysctl -n vm.loadavg)"
  echo "other apps running:"; ps -Ao rss,pcpu,comm -m | sed -n 2,9p | cut -c1-100; } | tee -a "$LOG"
if [[ "$(pmset -g batt | head -1)" != *"AC Power"* ]]; then echo "!! not on AC power" | tee -a "$LOG"; fi
if (( SWAP_MB > 1024 )) && [[ "${FORCE:-0}" != 1 ]]; then
  echo "!! ${SWAP_MB} MB of swap in use: restart the Mac and close other apps first (FORCE=1 to run anyway)" | tee -a "$LOG"
  exit 1
fi
caffeinate -i -w $$ &

step "sysinfo"         bash scripts/collect_sysinfo.sh
step "E0 benchmarks"   bash scripts/run_e0.sh ${Q[@]+"${Q[@]}"}
step "E0 roofline"     python3 analysis/roofline.py
step "E1 Figure 3"     bash scripts/run_e1.sh ${Q[@]+"${Q[@]}"}
step "E2-E4 llama.cpp" bash scripts/run_llm.sh ${Q[@]+"${Q[@]}"}
step "E5 P vs E cores" bash scripts/run_e5_mac.sh ${Q[@]+"${Q[@]}"}
step "E2-E5 figures"   python3 analysis/llm_plot.py
step "report"          make -C report PY=python3

echo "#### finished $(date)" | tee -a "$LOG"
pmset -g batt | head -2 | tee -a "$LOG"
