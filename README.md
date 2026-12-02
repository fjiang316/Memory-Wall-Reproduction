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
| E1 | Reproduction of paper Figure 3 (BERT-Base/Large vs GPT-2) | todo |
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

## Sharing with your partner (GitHub)

```bash
git init
git add .
git commit -m "E0 benchmarks"
gh repo create memwall --private --source=. --push   # or create the repo on github.com and push
```
