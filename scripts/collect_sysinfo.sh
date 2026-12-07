#!/usr/bin/env bash
# Record machine and software details for the report's Experimental Setup section.
set -u
cd "$(dirname "$0")/.."
mkdir -p results
out=results/sysinfo.txt
{
  echo "# collected: $(date -Iseconds)"
  if [[ "$(uname)" == "Darwin" ]]; then
    echo; echo "## hardware"; system_profiler SPHardwareDataType | grep -vE "Serial|UUID|Provisioning"
    echo; echo "## sysctl (cores, caches, memory)"
    sysctl hw.ncpu hw.memsize hw.cachelinesize hw.l1dcachesize hw.l2cachesize \
      hw.perflevel0.name hw.perflevel0.physicalcpu hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize \
      hw.perflevel1.name hw.perflevel1.physicalcpu hw.perflevel1.l1dcachesize hw.perflevel1.l2cachesize \
      hw.optional.arm.FEAT_DotProd hw.optional.arm.FEAT_FP16 hw.optional.arm.FEAT_I8MM hw.optional.arm.FEAT_BF16 2>/dev/null
    echo; echo "## OS"; sw_vers; uname -srvm
    echo; echo "## power"; pmset -g batt | head -2
    echo; echo "## compiler"; clang --version | head -1
  else
    echo; echo "## lscpu"; lscpu
    echo; echo "## cache sizes"; lscpu -C 2>/dev/null || true
    echo; echo "## memory (as seen by WSL; total RAM is limited by WSL config)"; free -h
    echo; echo "## kernel"; uname -srvm
    echo; echo "## gcc"; gcc --version | head -1
  fi
  echo; echo "## python + numpy BLAS"
  python3 -c "import sys, numpy; print(sys.version); print('numpy', numpy.__version__); numpy.show_config()" 2>&1
} > "$out"
echo "wrote $out"
echo "Reminder: fill in memory type/speed in results/sysinfo_manual.md (Task Manager -> Performance -> Memory)."
