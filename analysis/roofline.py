"""E0 analysis: roofline, cache-level bandwidth sweep, and DRAM bandwidth scaling.

Reads  results/e0_membw_dram.csv, results/e0_membw_sweep.csv, results/e0_flops.csv
Writes results/figures/{roofline,cache_sweep,dram_scaling}.{png,pdf}
       results/e0_summary.json  (peak numbers reused by E2-E5 predictions)

    python analysis/roofline.py
    python analysis/roofline.py --cache-kb 48 1280 18432   # L1d, L2, L3 for the cache plot
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

# Palette (fixed order; color follows the series, never its rank)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

# Decode arithmetic intensity ~ 2 FLOPs per weight / bytes per weight.
# GGUF Q8_0 stores 32 weights in 34 bytes; Q4_0 stores 32 weights in 18 bytes.
DECODE_FORMATS = {
    "FP32": 4.0,
    "FP16": 2.0,
    "Q8_0": 34 / 32,
    "Q4_0": 18 / 32,
}

# Single-column figure for a two-column paper (~3.4 in wide), 8-9 pt text.
plt.rcParams.update({
    "figure.figsize": (3.4, 2.5),
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # embed TrueType fonts (conference PDF checks)
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote results/figures/{name}.png/.pdf")


def load():
    dram = pd.read_csv(RES / "e0_membw_dram.csv")
    sweep = pd.read_csv(RES / "e0_membw_sweep.csv")
    flops = pd.read_csv(RES / "e0_flops.csv")
    return dram, sweep, flops


def summarize(dram, sweep, flops):
    max_t = int(dram.threads.max())
    read_peak = dram[dram.kernel == "read"].best_GBps.max()
    triad_peak = dram[dram.kernel == "triad"].best_GBps.max()
    flops = flops.copy()
    flops["label"] = flops["label"].fillna("").astype(str)
    simd = flops[flops.label.str.startswith("simd")]
    blas = flops[~flops.label.str.startswith("simd")]
    # Compute roof = what the CPU cores' own SIMD units reach. On x86 BLAS (OpenBLAS)
    # runs on those units too; on Apple Silicon BLAS (Accelerate) runs on the AMX
    # coprocessor, which llama.cpp's CPU kernels do not use -> use the SIMD peak there.
    fp32 = simd if len(simd) else blas[blas.dtype == "float32"]
    fp64 = blas[blas.dtype == "float64"]
    s = {
        "max_threads": max_t,
        "dram_read_GBps": round(float(read_peak), 2),
        "dram_triad_GBps": round(float(triad_peak), 2),
        "peak_fp32_GFLOPs": round(float(fp32.best_GFLOPs.max()), 1),
        "peak_fp64_GFLOPs": round(float(fp64.best_GFLOPs.max()), 1),
        "peak_fp32_1thread_GFLOPs": round(float(fp32[fp32.threads == 1].best_GFLOPs.max()), 1),
    }
    if len(simd):
        b32 = blas[blas.dtype == "float32"]
        s["peak_fp32_source"] = "core SIMD FMA (" + simd.label.iloc[0] + ")"
        s["peak_fp32_blas_GFLOPs"] = round(float(b32.best_GFLOPs.max()), 1)
    else:
        s["peak_fp32_source"] = "BLAS SGEMM"
    # Highest all-thread bandwidth in the sweep = on-chip cache roof (L1/L2 aggregate).
    sw = sweep[(sweep.kernel == "read") & (sweep.threads == sweep.threads.max())]
    s["cache_read_peak_GBps"] = round(float(sw.best_GBps.max()), 1)
    s["ridge_point_FLOP_per_byte"] = round(s["peak_fp32_GFLOPs"] / s["dram_read_GBps"], 2)
    s["decode_predictions"] = {
        fmt: {
            "arith_intensity": round(2 / bpw, 3),
            "attainable_GFLOPs": round(min(s["peak_fp32_GFLOPs"], 2 / bpw * s["dram_read_GBps"]), 1),
            "bound": "memory" if 2 / bpw < s["ridge_point_FLOP_per_byte"] else "compute",
        }
        for fmt, bpw in DECODE_FORMATS.items()
    }
    return s


def plot_roofline(s):
    bw, peak = s["dram_read_GBps"], s["peak_fp32_GFLOPs"]
    ridge = peak / bw
    xs = [2 ** (e / 8) for e in range(-32, 65)]  # 1/16 .. 256 FLOP/byte, dense so knees are exact
    fig, ax = plt.subplots()
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    roof = [min(peak, x * bw) for x in xs]
    ax.plot(xs, roof, color=INK, lw=1.8, zorder=3)
    if s.get("cache_read_peak_GBps", 0) > bw:
        cb = s["cache_read_peak_GBps"]
        ax.plot(xs, [min(peak, x * cb) for x in xs], color=INK2, lw=1.0, ls="--", zorder=2)
        knee = peak / cb  # where the cache roof meets the compute roof
        ax.annotate(f"cache {cb:.0f} GB/s", (knee, peak), textcoords="offset points",
                    xytext=(0, 5), ha="center", va="bottom", fontsize=7, color=INK2)
    if s.get("peak_fp32_blas_GFLOPs", 0) > peak * 1.2:  # e.g. Apple AMX via Accelerate
        pb = s["peak_fp32_blas_GFLOPs"]
        ax.plot(xs, [min(pb, x * bw) for x in xs], color=INK2, lw=1.0, ls=":", zorder=2)
        ax.text(xs[-1], pb * 1.15, f"BLAS/AMX {pb:.0f}", color=INK2, fontsize=7, ha="right")
        peak_top = pb
    else:
        peak_top = peak
    xd = 2 ** -2
    ax.annotate(f"DRAM {bw:.0f} GB/s", (xd, xd * bw), textcoords="offset points",
                xytext=(6, -6), fontsize=7, color=INK, va="top")
    ax.text(xs[-1], peak / 1.6, f"FP32 SIMD peak {peak:.0f} GFLOP/s" if "SIMD" in s.get("peak_fp32_source", "")
            else f"FP32 peak {peak:.0f} GFLOP/s", color=INK, fontsize=7, ha="right")
    ax.axvline(ridge, color=GRID, lw=1, zorder=1)
    ax.text(ridge * 1.08, 0.04, f"ridge {ridge:.1f}", color=INK2, fontsize=7,
            transform=ax.get_xaxis_transform())

    # Predicted decode points (hollow = prediction; replaced by measurements in E2/E3)
    for fmt, bpw in DECODE_FORMATS.items():
        ai = 2 / bpw
        y = min(peak, ai * bw)
        ax.plot(ai, y, "o", ms=6, mfc="white", mec=BLUE, mew=1.6, zorder=4)
        ax.annotate(fmt, (ai, y), textcoords="offset points", xytext=(4, -10), fontsize=7, color=INK)

    ax.set_ylim(top=peak_top * 2.5)  # headroom for roof labels
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Attainable GFLOP/s")
    ax.set_title("Roofline (hollow = predicted decode)", loc="left", color=INK)
    save(fig, "roofline")


CACHE_NAMES = ["L1d", "L2", "L3"]


def plot_cache_sweep(sweep, cache_kb, cache_total_kb):
    """Two panels: 1 thread (per-core cache sizes) and all threads (aggregate sizes).

    The x-axis is the TOTAL working set across threads, so with N threads each core
    only holds 1/N of it -- the cache boundaries move right to the chip-wide totals.
    """
    r = sweep[sweep.kernel == "read"]
    tmax = int(r.threads.max())
    panels = [(1, BLUE, "1 thread", cache_kb)]
    if tmax > 1:
        panels.append((tmax, ORANGE, f"{tmax} threads", cache_total_kb))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4, 2.3), sharey=True, squeeze=False)
    for ax, (t, color, label, marks) in zip(axes[0], panels):
        d = r[r.threads == t].sort_values("working_set_bytes")
        ax.set_xscale("log", base=2)
        ax.plot(d.working_set_bytes / 1024, d.best_GBps, color=color)
        for name, kb, ytxt in zip(CACHE_NAMES, marks or [], [0.97, 0.97, 0.86]):
            ax.axvline(kb, color=INK2, lw=0.8, ls=":")
            ax.text(kb * 1.1, ytxt, name, fontsize=6.5, color=INK2, va="top",
                    transform=ax.get_xaxis_transform())
        ax.set_title(label, loc="left", color=INK, fontsize=8)
        ax.set_xlabel("Total working set (KB)")
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=2, numticks=5))
    axes[0][0].set_ylabel("Read bandwidth (GB/s)")
    axes[0][0].set_ylim(bottom=0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "cache_sweep")


def plot_dram_scaling(dram):
    fig, ax = plt.subplots()
    for kernel, color in (("read", BLUE), ("triad", ORANGE)):
        d = dram[dram.kernel == kernel].sort_values("threads")
        ax.plot(d.threads, d.best_GBps, "-o", ms=4, color=color, label=kernel,
                mec="white", mew=1)
        ax.annotate(kernel, (d.threads.iloc[-1], d.best_GBps.iloc[-1]), textcoords="offset points",
                    xytext=(4, 0), fontsize=7, color=INK, va="center")
    ax.set_xscale("log", base=2)
    ticks = sorted(dram.threads.unique())
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("Threads")
    ax.set_ylabel("DRAM bandwidth (GB/s)")
    ax.set_title("DRAM bandwidth vs. threads", loc="left", color=INK)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "dram_scaling")


# cache sizes (KB) for the cache-sweep plot: per-core L1d, L2, last level; chip-wide totals
CACHES = {
    # i7-1260P: P-core L1d 48 KB, L2 1.25 MB, L3 18 MB; chip L1d 448 KB, L2 9 MB
    "i7-1260P": ([48, 1280, 18432], [448, 9216, 18432], ["L1d", "L2", "L3"]),
    # Apple M1: P-core L1d 128 KB, P-cluster L2 12 MB (shared by 4), SLC 8 MB;
    # chip L1d 4x128 + 4x64 KB, L2 12 + 4 MB
    "M1": ([128, 12288, 8192], [768, 16384, 8192], ["L1d", "L2", "SLC"]),
}


def detect_machine():
    import platform
    return "M1" if platform.system() == "Darwin" and platform.machine() == "arm64" else "i7-1260P"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--machine", default=detect_machine(), choices=list(CACHES))
    # i7-1260P defaults: P-core L1d 48 KB, P-core L2 1.25 MB, shared L3 18 MB
    p.add_argument("--cache-kb", type=float, nargs="*", default=None,
                   help="per-core L1d, L2, shared L3 (KB) for the 1-thread panel")
    # i7-1260P chip totals: L1d 4x48 + 8x32 = 448 KB; L2 4x1.25 MB + 2x2 MB = 9 MB; L3 18 MB
    p.add_argument("--cache-total-kb", type=float, nargs="*", default=None,
                   help="chip-wide L1d, L2, L3 (KB) for the all-threads panel")
    args = p.parse_args()
    per_core, total, names = CACHES[args.machine]
    args.cache_kb = args.cache_kb or per_core
    args.cache_total_kb = args.cache_total_kb or total
    global CACHE_NAMES
    CACHE_NAMES = names

    dram, sweep, flops = load()
    s = summarize(dram, sweep, flops)
    (RES / "e0_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    plot_roofline(s)
    plot_cache_sweep(sweep, args.cache_kb, args.cache_total_kb)
    plot_dram_scaling(dram)


if __name__ == "__main__":
    main()