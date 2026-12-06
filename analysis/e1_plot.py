"""E1 analysis: our version of the paper's Figure 3.

Four panels vs. sequence length, for BERT-Base, BERT-Large and GPT-2:
  (a) FLOPs   (b) memory traffic (MOPs)   (c) arithmetic intensity   (d) latency,
normalized to BERT-Base at the shortest length (the paper normalizes to L=128).

FLOPs/MOPs use the paper's 8-bit convention (1 byte per weight and activation)
from analysis/counts.py; latency comes from results/e1_latency.csv.

    python analysis/e1_plot.py                  # int8 latency (matches the paper's setup)
    python analysis/e1_plot.py --precision fp32
Writes results/figures/e1_fig3_<precision>.{png,pdf} and results/e1_summary_<precision>.csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from counts import MODELS, totals  # noqa: E402
from roofline import BLUE, GRID, INK, INK2, ORANGE, AQUA, save  # noqa: E402,F401

# GPT-2 is drawn first and thicker so BERT-Base stays visible where they coincide
# (equal FLOPs in panel a -- that overlap is the paper's point).
SERIES = [("gpt2", ORANGE, 3.0), ("bert-large", AQUA, 1.5), ("bert-base", BLUE, 1.5)]
LEGEND_ORDER = ["BERT-Base", "BERT-Large", "GPT-2"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", default="int8", choices=["int8", "fp32"])
    p.add_argument("--csv", default=str(ROOT / "results" / "e1_latency.csv"))
    args = p.parse_args()

    lat = pd.read_csv(args.csv)
    lat = lat[lat.precision == args.precision]
    # keep the most recent run for each (model, L) if the CSV has repeats
    lat = lat.groupby(["model", "L"], as_index=False).last()
    ref = lat[(lat.model == "bert-base")].sort_values("L").iloc[0]
    lat["norm_latency"] = lat.median_s / ref.median_s

    rows = []
    for _, r in lat.iterrows():
        c = totals(r.model, int(r.L))
        rows.append({**c, "median_s": r.median_s, "norm_latency": r.norm_latency})
    df = pd.DataFrame(rows).sort_values(["model", "L"])
    out_csv = ROOT / "results" / f"e1_summary_{args.precision}.csv"
    df.to_csv(out_csv, index=False, float_format="%.4g")

    panels = [
        ("GFLOPs", "(a) FLOPs (G)"),
        ("MOPs_GB", "(b) Memory traffic (GB)"),
        ("arith_intensity", "(c) Arith. intensity (FLOP/B)"),
        ("norm_latency", f"(d) Latency, normalized ({args.precision})"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95))
    for ax, (col, title) in zip(axes, panels):
        for model, color, lw in SERIES:
            d = df[df.model == model]
            if d.empty:
                continue
            ax.plot(d.L, d[col], "-o", lw=lw, ms=3.5, color=color, mec="white", mew=0.8,
                    label=MODELS[model].name)
        ax.set_xscale("log", base=2)
        Ls = sorted(df.L.unique())
        ax.set_xticks(Ls, [str(L) for L in Ls], fontsize=6.5)
        ax.minorticks_off()
        if col != "GFLOPs":
            ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=7.5, color=INK)
        ax.set_xlabel("Sequence length", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in LEGEND_ORDER if n in labels]
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.tight_layout(w_pad=0.6)
    save(fig, f"e1_fig3_{args.precision}")

    # The headline comparison: GPT-2 vs BERT-Base at equal lengths
    piv = df.pivot(index="L", columns="model", values="median_s")
    if {"gpt2", "bert-base"} <= set(piv.columns):
        print("\nGPT-2 latency / BERT-Base latency (same L, ~same FLOPs):")
        for L, r in piv.dropna(subset=["gpt2", "bert-base"]).iterrows():
            print(f"  L={L:5d}: {r.gpt2 / r['bert-base']:6.1f}x")
    print(f"\nwrote {out_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
