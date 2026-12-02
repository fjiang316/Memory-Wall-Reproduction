#!/usr/bin/env bash
# Record machine and software details for the report's Experimental Setup section.
set -u
cd "$(dirname "$0")/.."
mkdir -p results
out=results/sysinfo.txt
{
  echo "# collected: $(date -Iseconds)"
  echo; echo "## lscpu"; lscpu
  echo; echo "## cache sizes"; lscpu -C 2>/dev/null || true
  echo; echo "## memory (as seen by WSL; total RAM is limited by WSL config)"; free -h
  echo; echo "## kernel"; uname -a
  echo; echo "## gcc"; gcc --version | head -1
  echo; echo "## python + numpy BLAS"
  python3 -c "import sys, numpy; print(sys.version); print('numpy', numpy.__version__); numpy.show_config()" 2>&1
} > "$out"
echo "wrote $out"
echo "Reminder: fill in memory type/speed in results/sysinfo_manual.md (Task Manager -> Performance -> Memory)."
