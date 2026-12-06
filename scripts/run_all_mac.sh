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

echo "#### run_all_mac.sh ${Q[*]} started $(date)" | tee -a "$LOG"
pmset -g batt | head -2 | tee -a "$LOG"
caffeinate -i -w $$ &

step "sysinfo"         bash scripts/collect_sysinfo.sh
step "E0 benchmarks"   bash scripts/run_e0.sh "${Q[@]}"
step "E0 roofline"     python3 analysis/roofline.py
step "E1 Figure 3"     bash scripts/run_e1.sh "${Q[@]}"
step "E2-E4 llama.cpp" bash scripts/run_llm.sh "${Q[@]}"
step "E5 P vs E cores" bash scripts/run_e5_mac.sh "${Q[@]}"
step "E2-E5 figures"   python3 analysis/llm_plot.py
step "report"          make -C report PY=python3

echo "#### finished $(date)" | tee -a "$LOG"
pmset -g batt | head -2 | tee -a "$LOG"
