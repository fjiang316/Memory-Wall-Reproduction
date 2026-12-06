# Memory Wall Reproduction

Course project (Computer Architecture, Option 1): reproducing the CPU profiling result
from *"AI and Memory Wall"* (Gholami et al., IEEE Micro 2024) on an Intel Core i7-1260P
laptop, and testing whether its memory-bound conclusions still hold.

**Focus: hardware.** LLMs are only the workload. Every result is explained with memory
bandwidth, arithmetic intensity, the roofline model, ISA and core microarchitecture.

## Repository layout

```
bench/        benchmark sources (C and Python)
scripts/      run scripts, one per experiment (E0-E5)
analysis/     plotting / analysis scripts
results/      raw CSV output (committed) + figures/
report/       LaTeX report (ISCA'19 template) -- added later
models/       downloaded/converted model files (NOT committed, see .gitignore)
```

## Experiments

| ID | What | Status |
|----|------|--------|
| E0 | Machine characterization: DRAM bandwidth, cache-level bandwidth sweep, peak GFLOP/s, roofline | scripts ready |
| E1 | Reproduction of paper Figure 3 (BERT-Base/Large vs GPT-2) | scripts ready |
| E2 | H1: bandwidth model predicts decode speed | todo |
| E3 | H2: quantization speedup vs bytes saved | todo |
| E4 | H3: batch size / prompt length flips the bottleneck | todo |
| E5 | H4: performance vs efficiency cores | todo |

## One-time setup (Windows 11 laptop)

### 1. WSL2 (Ubuntu) for the C benchmarks

In PowerShell **as Administrator**:

```powershell
wsl --install -d Ubuntu
```

Reboot if asked, open "Ubuntu" from the Start menu, create a user, then:

```bash
sudo apt update
sudo apt install -y build-essential python3-venv python3-pip git
```

Note: WSL2 sees all 16 logical CPUs and, by default, half the RAM (8 GB). That is enough for E0.

### 2. Python environment (inside WSL)

```bash
cd ~                                   # or wherever you keep the repo
git clone <your-repo-url> memwall      # or unzip the project here
cd memwall
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running E0 (Day 1)

Before running: plug in the laptop, set Windows power mode to **Best performance**,
close other apps (browser, Teams, etc.).

```bash
source .venv/bin/activate
bash scripts/collect_sysinfo.sh      # records CPU, compiler, memory info
bash scripts/run_e0.sh               # ~10-15 min
python analysis/roofline.py          # makes figures in results/figures/
```

Outputs:

- `results/e0_membw_dram.csv`   DRAM bandwidth vs thread count (triad + read kernels)
- `results/e0_membw_sweep.csv`  bandwidth vs working-set size (cache levels)
- `results/e0_flops.csv`        peak GFLOP/s from large matrix multiplies
- `results/sysinfo.txt`         machine/compiler details for the report
- `results/figures/roofline.{png,pdf}`, `results/figures/cache_sweep.{png,pdf}`

Also fill in by hand (for the report's setup table): memory type and speed from
Windows **Task Manager -> Performance -> Memory** -> add it to `results/sysinfo_manual.md`.

## Running E1 (Day 2): reproduce Figure 3

One-time install (inside the venv, in WSL). The CPU-only PyTorch build is much
smaller than the default one:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt          # adds transformers
```

Run (plugged in, Best performance, other apps closed):

```bash
bash scripts/run_e1.sh --quick           # 1-minute smoke test first
bash scripts/run_e1.sh                   # full run, ~15-30 min
```

The first full run downloads BERT-Base, BERT-Large and GPT-2 (~2 GB total) from
Hugging Face. If downloads fail, add `--random-init`: same layer shapes, same timings.

Outputs:

- `results/e1_flop_check.txt`   our analytic FLOPs vs PyTorch's FLOP counter
- `results/e1_latency.csv`      raw latencies (median/min/max of 5 runs)
- `results/e1_summary_{int8,fp32}.csv`  FLOPs, MOPs, arithmetic intensity, latency per model and length
- `results/figures/e1_fig3_{int8,fp32}.{png,pdf}`  our version of the paper's Figure 3

How it maps to the paper: see the docstrings in `analysis/counts.py` (what is counted,
why the GPT-2 LM head is excluded from FLOPs) and `bench/e1_fig3.py` (what is timed).

## Sharing with your partner (GitHub)

```bash
git init
git add .
git commit -m "E0 benchmarks"
gh repo create memwall --private --source=. --push   # or create the repo on github.com and push
```
