"""E2-E5 analysis: llama.cpp results explained with the E0 roofline.

Every figure has a hardware quantity on an axis (GB/s, GFLOP/s, FLOP/byte, cores).

  E2 (H1)  results/e2_models.csv, e2_threads.csv -> figures/e2_bandwidth_model, e2_threads
           Model: decode reads every weight once per token, so
               tokens/s  ~=  DRAM bandwidth / model bytes
           "Effective bandwidth" = model bytes x tokens/s (what decode actually streamed).
           Model bytes exclude token_embd: decode looks up one row of it per token.
  E3 (H2)  results/e3_quant.csv                    -> figures/e3_quant
           Speedup of each format over F32, decode vs prefill, against the byte ratio.
  E4 (H3)  results/e4_batched.jsonl, e4_ubatch.csv -> figures/e4_batch
           B tokens per weight read => arithmetic intensity ~= 2*B*params / model bytes.
  E5 (H4)  results/e5_cores.csv (from Windows)     -> figures/e5_cores

Writes results/llm_summary.json with the headline numbers for the report.

    python analysis/llm_plot.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
from roofline import AQUA, BLUE, GRID, INK, INK2, ORANGE, save  # noqa: E402

E0 = json.loads((RES / "e0_summary.json").read_text())
BW = E0["dram_read_GBps"]          # GB/s
PEAK = E0["peak_fp32_GFLOPs"]      # GFLOP/s
FMT_ORDER = ["F32", "F16", "Q8_0", "Q4_K_M", "Q4_0"]
FMT_COLOR = {"F32": INK2, "F16": BLUE, "Q8_0": AQUA, "Q4_0": ORANGE, "Q4_K_M": "#a05cd6"}
SIZE_MARK = {"0.5b": "o", "1.5b": "s", "3b": "^"}
summary = {"machine": {"dram_read_GBps": BW, "peak_fp32_GFLOPs": PEAK}}


def tag(fname: str):
    """'models/qwen2.5-1.5b-Q4_0.gguf' -> ('1.5b', 'Q4_0')."""
    stem = Path(str(fname)).stem.replace("qwen2.5-", "")
    size, fmt = stem.split("-", 1)
    return size, fmt


_EMBD = {}


def embd(fname):
    """(bytes, params) of the token-embedding table in a GGUF file. Decode reads only one
    row of it per token (a lookup, not a GEMV), so it is not part of the weight stream.
    The output projection is a separate tensor in these files and *is* streamed."""
    key = Path(str(fname)).name
    if key not in _EMBD:
        sys.path.insert(0, str(ROOT / "third_party" / "llama.cpp" / "gguf-py"))
        from gguf import GGUFReader
        t = next(t for t in GGUFReader(ROOT / "models" / key).tensors if t.name == "token_embd.weight")
        _EMBD[key] = (int(t.n_bytes), int(t.n_elements))
    return _EMBD[key]


def add_stream(d, col="model_filename"):
    """GB = weight bytes streamed per token; mm_params = weights used in GEMV/GEMM."""
    e = d[col].map(embd)
    d["GB"] = (d.model_size - e.str[0]) / 1e9
    d["mm_params"] = d.model_n_params - e.str[1]
    return d


def load_bench(name):
    p = RES / name
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d[["size", "fmt"]] = d.model_filename.apply(lambda f: pd.Series(tag(f)))
    add_stream(d)
    d["kind"] = d.n_gen.apply(lambda g: "decode" if g > 0 else "prefill")
    return d


# ---------------------------------------------------------------------- E2
def e2():
    d = load_bench("e2_models.csv")
    if d is None:
        return
    # A model x format that is missing from E2b (e.g. a run lost to memory pressure) is
    # taken from E3, which measures the identical test (tg128, same thread count).
    q = load_bench("e3_quant.csv")
    if q is not None:
        q = q[(q.kind == "decode") & q.fmt.isin(["F16", "Q8_0", "Q4_0"])
              & q.n_threads.isin(d.n_threads.unique())]
        have = set(zip(d["size"], d.fmt))
        extra = q[[(a, b) not in have for a, b in zip(q["size"], q.fmt)]]
        if len(extra):
            print("E2: from E3:", ", ".join(f"{a} {b}" for a, b in zip(extra["size"], extra.fmt)))
            d = pd.concat([d, extra], ignore_index=True)
    d["pred_ts"] = BW / d.GB
    d["eff_GBps"] = d.GB * d.avg_ts
    d["frac_of_pred"] = d.avg_ts / d.pred_ts
    cols = ["size", "fmt", "GB", "n_threads", "avg_ts", "stddev_ts", "pred_ts", "eff_GBps", "frac_of_pred"]
    d[cols].to_csv(RES / "e2_summary.csv", index=False, float_format="%.4g")
    summary["e2"] = {
        "frac_of_prediction_min": round(d.frac_of_pred.min(), 3),
        "frac_of_prediction_max": round(d.frac_of_pred.max(), 3),
        "frac_of_prediction_median": round(d.frac_of_pred.median(), 3),
        "eff_GBps_max": round(d.eff_GBps.max(), 1),
        "rows": d[cols].round(3).to_dict("records"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    xs = [d.GB.min() * 0.7, d.GB.max() * 1.4]
    ax = axes[0]
    ax.plot(xs, [BW / x for x in xs], color=INK, lw=1.2, ls="--", zorder=1)
    ax.text(0.97, 0.95, f"dashed: {BW:.0f} GB/s ÷ model size", transform=ax.transAxes, ha="right",
            fontsize=6.5, color=INK)
    ax2 = axes[1]
    ax2.axhline(BW, color=INK, lw=1.2, ls="--")
    ax2.text(xs[0], BW * 1.03, f"DRAM read roof {BW:.0f} GB/s (E0)", fontsize=6.5, color=INK, va="bottom")
    for _, r in d.iterrows():
        kw = dict(marker=SIZE_MARK.get(r["size"], "o"), ms=5.5, color=FMT_COLOR.get(r.fmt, INK),
                  mec="white", mew=0.8, ls="none")
        ax.plot(r.GB, r.avg_ts, **kw)
        ax2.plot(r.GB, r.eff_GBps, **kw)
    for a in axes:
        a.set_xscale("log")
        a.set_xlabel("Weight bytes streamed per token (GB)")
    ax.set_yscale("log")
    ax.set_ylabel("Decode tokens/s")
    ax.set_title("(a) Decode speed vs. bandwidth model", loc="left", fontsize=8, color=INK)
    ax2.set_ylabel("Effective bandwidth (GB/s)")
    ax2.set_ylim(0, BW * 1.25)
    ax2.set_title("(b) Bytes streamed per second", loc="left", fontsize=8, color=INK)
    # legend: formats by color, sizes by marker
    h = [plt.Line2D([], [], color=FMT_COLOR[f], marker="o", ls="none", ms=5, label=f)
         for f in FMT_ORDER if f in set(d.fmt)]
    h += [plt.Line2D([], [], color=INK2, marker=m, ls="none", ms=5, label=s.upper())
          for s, m in SIZE_MARK.items() if s in set(d["size"])]
    fig.legend(handles=h, loc="upper center", ncol=len(h), frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.0)
    save(fig, "e2_bandwidth_model")

    t = load_bench("e2_threads.csv")
    if t is None:
        return
    t["eff_GBps"] = t.GB * t.avg_ts
    dram = pd.read_csv(RES / "e0_membw_dram.csv")
    dram = dram[dram.kernel == "read"].sort_values("threads")
    fig, ax = plt.subplots()
    ax.plot(dram.threads, dram.best_GBps, "-o", ms=4, color=INK2, mec="white", label="E0 DRAM read (membw)")
    ax.plot(t.n_threads, t.eff_GBps, "-s", ms=4, color=ORANGE, mec="white",
            label=f"decode, {t['size'].iloc[0].upper()} {t.fmt.iloc[0]}")
    ax.set_xscale("log", base=2)
    ticks = sorted(set(t.n_threads) | set(dram.threads))
    ax.set_xticks(ticks, [str(int(x)) for x in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Threads")
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.set_ylim(bottom=0)
    ax.set_title("Decode bandwidth vs. threads", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "e2_threads")
    summary["e2_threads"] = t[["n_threads", "avg_ts", "eff_GBps"]].round(2).to_dict("records")


# ---------------------------------------------------------------------- E3
def e3():
    d = load_bench("e3_quant.csv")
    if d is None:
        return
    rows = []
    for (size, kind), g in d.groupby(["size", "kind"]):
        g = g.set_index("fmt")
        base_fmt = "F32" if "F32" in g.index else "F16"
        for fmt, r in g.iterrows():
            rows.append({
                "size": size, "kind": kind, "fmt": fmt, "GB": r.GB, "avg_ts": r.avg_ts,
                "baseline": base_fmt,
                "speedup": r.avg_ts / g.loc[base_fmt, "avg_ts"],
                "byte_ratio": g.loc[base_fmt, "GB"] / r.GB,
                "bits_per_weight": 8 * r.model_size / r.model_n_params,
                "eff_GBps": r.GB * r.avg_ts if kind == "decode" else float("nan"),
                "GFLOPs": 2 * r.mm_params * r.avg_ts / 1e9,
            })
    s = pd.DataFrame(rows)
    s["fmt"] = pd.Categorical(s.fmt, FMT_ORDER, ordered=True)
    s = s.sort_values(["size", "kind", "fmt"])
    s.to_csv(RES / "e3_summary.csv", index=False, float_format="%.4g")
    summary["e3"] = s.round(3).astype({"fmt": str}).to_dict("records")

    sizes = sorted(s["size"].unique(), key=lambda x: float(x[:-1]))
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.4 * len(sizes) if len(sizes) > 1 else 3.4, 2.5),
                             squeeze=False, sharey=True)
    for ax, size in zip(axes[0], sizes):
        g = s[s["size"] == size]
        fmts = [f for f in FMT_ORDER if f in set(g.fmt.astype(str))]
        x = range(len(fmts))
        dec = g[g.kind == "decode"].set_index("fmt").reindex(fmts)
        pre = g[g.kind == "prefill"].set_index("fmt").reindex(fmts)
        w = 0.36
        ax.bar([i - w / 2 for i in x], dec.speedup, w, color=ORANGE, label="decode (tg)")
        ax.bar([i + w / 2 for i in x], pre.speedup, w, color=BLUE, label="prefill (pp)")
        ax.plot(list(x), dec.byte_ratio, "_", ms=16, mew=2, color=INK, label="bytes saved (ideal)")
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_xticks(list(x), [f"{f}\n{b:.1f} b/w" for f, b in zip(fmts, dec.bits_per_weight)], fontsize=6.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Qwen2.5-{size.upper()} (vs. {dec.baseline.iloc[0]})", loc="left", fontsize=8, color=INK)
    axes[0][0].set_ylabel("Speedup over baseline (×)")
    axes[0][0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "e3_quant")


# ---------------------------------------------------------------------- E4
def params_lookup():
    """model file name -> (params, bytes), from any llama-bench CSV we have."""
    out = {}
    for name in ("e4_ubatch.csv", "e3_quant.csv", "e2_models.csv", "e2_threads.csv"):
        d = load_bench(name)
        if d is not None:
            for _, r in d.iterrows():
                out[Path(r.model_filename).name] = (r.mm_params, r.GB * 1e9)
    return out


def e4():
    pb = RES / "e4_batched.jsonl"
    if not pb.exists():
        return
    look = params_lookup()
    b = pd.DataFrame([json.loads(x) for x in pb.read_text().splitlines() if x.strip()])
    b[["size", "fmt"]] = b.model.apply(lambda f: pd.Series(tag(f)))
    b["params"] = b.model.map(lambda m: look.get(m, (float("nan"),) * 2)[0])
    b["bytes"] = b.model.map(lambda m: look.get(m, (float("nan"),) * 2)[1])
    b["AI"] = 2 * b.pl * b.params / b.bytes          # FLOP per weight byte, B tokens per pass
    b["GFLOPs"] = 2 * b.params * b.speed_tg / 1e9
    u = load_bench("e4_ubatch.csv")
    if u is not None:
        u["AI"] = 2 * u.n_ubatch * u.mm_params / (u.GB * 1e9)
        u["GFLOPs"] = 2 * u.mm_params * u.avg_ts / 1e9
    keep = ["model", "pl", "speed_tg", "AI", "GFLOPs"]
    b[keep].to_csv(RES / "e4_summary.csv", index=False, float_format="%.4g")
    summary["e4_batched"] = b[keep].round(3).to_dict("records")
    if u is not None:
        summary["e4_ubatch"] = u[["fmt", "n_ubatch", "avg_ts", "AI", "GFLOPs"]].round(3).to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]
    for fmt, g in b.groupby("fmt"):
        g = g.sort_values("pl")
        ax.plot(g.pl, g.speed_tg, "-o", ms=4, color=FMT_COLOR.get(fmt, INK), mec="white", label=fmt)
        # memory-bound ideal: every sequence gets a token for one weight pass
        ax.plot(g.pl, g.speed_tg.iloc[0] * g.pl, ":", lw=0.9, color=FMT_COLOR.get(fmt, INK))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Batch size (parallel sequences)")
    ax.set_ylabel("Aggregate decode tokens/s")
    ax.set_title("(a) Decode throughput vs. batch", loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=6.5, title="dotted: linear scaling", title_fontsize=6)

    ax = axes[1]
    xs = [2 ** (e / 8) for e in range(-8, 8 * 12)]
    ax.plot(xs, [min(PEAK, x * BW) for x in xs], color=INK, lw=1.6)
    # int8 dot-product roof (SDOT: 16 int8 MACs per 128-bit op vs 4 FP32 FMAs), theoretical
    ax.plot(xs, [min(4 * PEAK, x * BW) for x in xs], ":", color=INK2, lw=1.0)
    ax.text(xs[-1], 4 * PEAK * 1.08, "int8 SDOT roof (4x FP32, theor.)", fontsize=6, color=INK2, ha="right")
    ax.text(xs[-1], PEAK * 1.08, f"FP32 SIMD {PEAK:.0f}", fontsize=6, color=INK, ha="right")
    ax.axvline(PEAK / BW, color=GRID, lw=1)
    ax.text(PEAK / BW * 1.1, 0.04, f"ridge {PEAK / BW:.1f}", fontsize=6.5, color=INK2,
            transform=ax.get_xaxis_transform())
    for fmt, g in b.groupby("fmt"):
        g = g.sort_values("pl")
        ax.plot(g.AI, g.GFLOPs, "-o", ms=4, color=FMT_COLOR.get(fmt, INK), mec="white",
                label=f"{fmt} decode, batch 1-{int(g.pl.max())}")
    if u is not None:
        for fmt, g in u.groupby("fmt"):
            g = g.sort_values("n_ubatch")
            ax.plot(g.AI, g.GFLOPs, "--s", ms=3.5, mfc="white", color=FMT_COLOR.get(fmt, INK),
                    label=f"{fmt} prefill, ubatch 1-{int(g.n_ubatch.max())}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP/byte of weights)")
    ax.set_ylabel("Achieved GFLOP/s")
    ax.set_title("(b) On the E0 roofline", loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.tight_layout(w_pad=1.0)
    save(fig, "e4_batch")


# ---------------------------------------------------------------------- E5
def e5():
    p = RES / "e5_cores.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    add_stream(d)
    d["kind"] = d.n_gen.apply(lambda g: "decode" if g > 0 else "prefill")
    order = list(dict.fromkeys(d.config))
    dec = d[d.kind == "decode"].set_index("config").reindex(order)
    pre = d[d.kind == "prefill"].set_index("config").reindex(order)
    dec["eff_GBps"] = dec.GB * dec.avg_ts
    pre["GFLOPs"] = 2 * pre.mm_params * pre.avg_ts / 1e9
    summary["e5"] = {
        "decode": dec[["n_logical", "avg_ts", "eff_GBps"]].round(2).reset_index().to_dict("records"),
        "prefill": pre[["n_logical", "avg_ts", "GFLOPs"]].round(2).reset_index().to_dict("records"),
    }
    mb = RES / "e5_membw.csv"
    if mb.exists():  # macOS run: membw per core set, drawn next to decode bandwidth
        m = pd.read_csv(mb).set_index("config").reindex(order)
        dec["membw"] = m.best_GBps
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    y = range(len(order))
    if "membw" in dec:
        axes[0].barh([i + 0.2 for i in y], dec.membw, 0.4, color=INK2, label="membw read (E5a)")
        axes[0].barh([i - 0.2 for i in y], dec.eff_GBps, 0.4, color=ORANGE, label="decode (E5b)")
        axes[0].legend(frameon=False, fontsize=6, loc="center right")
    else:
        axes[0].barh(list(y), dec.eff_GBps, color=ORANGE)
    labels = [f"{c} [{int(n)}]" for c, n in zip(order, dec.n_logical)]
    axes[0].axvline(BW, color=INK, ls="--", lw=1)
    axes[0].text(BW, len(order) - 0.4, f" DRAM {BW:.0f}", fontsize=6.5, color=INK)
    axes[0].set_xlabel("Bandwidth (GB/s)")
    axes[0].set_title("(a) Decode (memory-bound)", loc="left", fontsize=8, color=INK)
    axes[1].barh(list(y), pre.GFLOPs, color=BLUE)
    axes[1].set_xlabel("Prefill achieved GFLOP/s")
    axes[1].set_title("(b) Prefill (compute-bound)", loc="left", fontsize=8, color=INK)
    axes[0].set_yticks(list(y), labels, fontsize=6.5)
    axes[0].invert_yaxis()
    for a in axes:
        a.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "e5_cores")


if __name__ == "__main__":
    for f in (e2, e3, e4, e5):
        f()
    (RES / "llm_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("wrote results/llm_summary.json")
