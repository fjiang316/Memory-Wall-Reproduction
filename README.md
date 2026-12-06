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
| E0 | Machine characterization: DRAM bandwidth, cache-level bandwidth sweep, peak GFLOP/s, roofline | **done** (i7-1260P) |
| E1 | Reproduction of paper Figure 3 (BERT-Base/Large vs GPT-2) | scripts ready |
| E2 | H1: bandwidth model predicts decode speed | scripts ready (`scripts/run_llm.sh`) |
| E3 | H2: quantization speedup vs bytes saved | scripts ready (`scripts/run_llm.sh`) |
| E4 | H3: batch size flips the bottleneck | scripts ready (`scripts/run_llm.sh`) |
| E5 | H4: performance vs efficiency cores | scripts ready (`scripts/run_e5.ps1`, Windows) |
| Report | ISCA'19 template, `report/` | draft; numbers fill in from `results/` |

## Run order on the i7 laptop (everything left to do)

All in WSL unless marked. Plugged in, Windows power mode **Best performance**, other apps closed.

```bash
cd ~/Memory-Wall-Reproduction && git pull && source cse240a/bin/activate
sudo apt install -y cmake curl                       # once, for llama.cpp
pip install torch --index-url https://download.pytorch.org/whl/cpu   # once, for E1
pip install -r requirements.txt

bash scripts/run_e1.sh --quick && bash scripts/run_e1.sh    # E1, ~15-30 min
bash scripts/setup_llama.sh                                 # builds llama.cpp, downloads models, ~20-40 min
bash scripts/run_llm.sh --quick                             # 2-min smoke test
bash scripts/run_llm.sh                                     # E2+E3+E4, ~30-45 min
python3 analysis/llm_plot.py
```

E5 (Windows PowerShell, not WSL), from the repo folder as Windows sees it:

```powershell
cd \\wsl.localhost\Ubuntu\home\<you>\Memory-Wall-Reproduction
powershell -ExecutionPolicy Bypass -File scripts\run_e5.ps1        # ~10-15 min
```

Back in WSL:

```bash
python3 analysis/llm_plot.py
cd report && make && cd ..              # report/main.pdf; red ?? = experiment not run yet
git add results report && git commit -m "E1-E5 results" && git push
```

Also fill in `results/sysinfo_manual.md` (memory speed from Task Manager -> Performance -> Memory).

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

## Running E2-E5 (llama.cpp): details

`scripts/setup_llama.sh` clones llama.cpp at the pinned release (b13024) into
`third_party/` (not committed), builds it CPU-only with `GGML_NATIVE=ON`, downloads
Qwen2.5-Instruct 0.5B/1.5B (FP16) and 3B (Q8_0, Q4_0) from Hugging Face, and makes
F32/Q8_0/Q4_0/Q4_K_M from each FP16 file with `llama-quantize`, so all formats of one
model share the same weights. Needs ~20 GB of disk. `BIG=1` also makes the 6 GB F32
1.5B file (only if WSL has more than 8 GB of RAM).

`scripts/run_llm.sh [--quick] [e2] [e3] [e4]` writes:

- `results/e2_threads.csv`, `results/llm_threads.txt`  decode thread sweep, best thread count
- `results/e2_models.csv`   decode tokens/s for every model x format (H1)
- `results/e3_quant.csv`    decode tg128 + prefill pp512 per format (H2)
- `results/e4_batched.jsonl`, `results/e4_ubatch.csv`  batched decode 1-64, prefill micro-batch 1-512 (H3)

`scripts/run_e5.ps1` (Windows) reads the P/E-core map from Windows, downloads the
official llama.cpp b13024 Windows CPU build, and pins llama-bench to six core sets ->
`results/e5_cpusets.csv`, `results/e5_cores.csv` (H4).

`analysis/llm_plot.py` -> `results/figures/e2_*.png, e3_quant, e4_batch, e5_cores` and
`results/llm_summary.json`. `analysis/make_numbers.py` (run by `make` in `report/`)
turns every result into a LaTeX macro in `report/numbers.tex`, so the report text
updates itself when results change.

## Sharing with your partner (GitHub)

```bash
git init
git add .
git commit -m "E0 benchmarks"
gh repo create memwall --private --source=. --push   # or create the repo on github.com and push
```
