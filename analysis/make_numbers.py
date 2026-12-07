"""Write report/numbers.tex: every measured number the report quotes, as LaTeX macros.

The report never types a measured number by hand; it uses these macros, so rerunning
an experiment and this script updates the text. Missing results become a red "??".

    python analysis/make_numbers.py
"""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
out = {}


def put(name, value, fmt="{:.1f}"):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return
    out[name] = fmt.format(value) if not isinstance(value, str) else value


# ---------------------------------------------------------------- E0
e0 = json.loads((RES / "e0_summary.json").read_text())
put("BWread", e0["dram_read_GBps"])
put("BWtriad", e0["dram_triad_GBps"])
put("PeakFP", e0["peak_fp32_GFLOPs"], "{:.0f}")
put("PeakFPsingle", e0["peak_fp32_1thread_GFLOPs"], "{:.0f}")
put("PeakDP", e0["peak_fp64_GFLOPs"], "{:.0f}")
put("CacheBW", e0["cache_read_peak_GBps"], "{:.0f}")
put("Ridge", e0["ridge_point_FLOP_per_byte"])
dram = pd.read_csv(RES / "e0_membw_dram.csv")
rd = dram[dram.kernel == "read"].set_index("threads").best_GBps
put("BWreadOne", rd.loc[rd.index.min()])
fl = pd.read_csv(RES / "e0_flops.csv")
simd = fl[(fl.dtype == "float32") & fl.label.astype(str).str.startswith("simd")].groupby("threads").best_GFLOPs.max()
blas = fl[(fl.dtype == "float32") & (fl.label.astype(str) == "blas")].groupby("threads").best_GFLOPs.max()
f32 = simd if len(simd) else blas
put("PeakFPthreads", int(f32.idxmax()), "{}")
put("PeakFPallthreads", f32.loc[f32.index.max()], "{:.0f}")
if 4 in f32.index:
    put("PeakFPfour", f32.loc[4], "{:.0f}")        # the four P-cores
if len(blas):
    put("PeakBLASone", blas.loc[blas.index.min()], "{:.0f}")
# working-set sweep, one thread (runs on a P-core): M1 P-core L1d 128 KB, P-cluster
# L2 12 MB (SLC 8 MB is smaller than L2, so it adds no visible level), then DRAM
sw = pd.read_csv(RES / "e0_membw_sweep.csv")
s1 = sw[(sw.kernel == "read") & (sw.threads == 1)]
KB, MB = 1024, 1024**2
put("LoneBW", s1[s1.working_set_bytes <= 96 * KB].best_GBps.max(), "{:.0f}")
put("LtwoBW", s1[(s1.working_set_bytes >= 512 * KB) & (s1.working_set_bytes <= 6 * MB)].best_GBps.median(), "{:.0f}")
put("LdramOneBW", s1[s1.working_set_bytes >= 64 * MB].best_GBps.median(), "{:.0f}")
s8 = sw[(sw.kernel == "read") & (sw.threads == sw.threads.max())]
put("LdramAllBW", s8[s8.working_set_bytes >= 64 * MB].best_GBps.median(), "{:.0f}")
put("BWpeakTheory", 68.3)
put("BWfrac", 100 * e0["dram_read_GBps"] / 68.3, "{:.0f}")

# ---------------------------------------------------------------- E1
for prec in ("int8", "fp32"):
    p = RES / f"e1_summary_{prec}.csv"
    if not p.exists():
        continue
    d = pd.read_csv(p)
    piv = d.pivot(index="L", columns="model", values="median_s")
    P = {"int8": "Int", "fp32": "Fp"}[prec]   # TeX macro names cannot contain digits
    for L in (128, 256, 512):
        if L in piv.index and {"gpt2", "bert-base"} <= set(piv.columns):
            Lw = {128: "A", 256: "B", 512: "C"}[L]
            put(f"EoneRatio{P}{Lw}", piv.loc[L, "gpt2"] / piv.loc[L, "bert-base"])
            put(f"EoneGPT{P}{Lw}", piv.loc[L, "gpt2"], "{:.2f}")
            put(f"EoneBERT{P}{Lw}", piv.loc[L, "bert-base"] * 1000, "{:.0f}")
    if "bert-large" in piv.columns and 128 in piv.index:
        put(f"EoneLargeRatio{P}", piv.loc[128, "bert-large"] / piv.loc[128, "bert-base"])
# analytic counts (no measurement needed), 8-bit convention as in the paper
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis"))
from counts import totals  # noqa: E402
ab, ag = totals("bert-base", 128), totals("gpt2", 128)
put("EoneAIbert", ab["arith_intensity"], "{:.0f}")
put("EoneAIgpt", ag["arith_intensity"], "{:.1f}")
put("EoneAIratio", ab["arith_intensity"] / ag["arith_intensity"], "{:.0f}")
put("EoneGflopBert", ab["GFLOPs"])
put("EoneGflopGpt", ag["GFLOPs"])
put("EoneMopRatio", ag["MOPs_GB"] / ab["MOPs_GB"], "{:.0f}")
# per-token decode time of GPT-2 and implied bandwidth (fp32 weights, 124M params)
p = RES / "e1_summary_fp32.csv"
if p.exists():
    d = pd.read_csv(p)
    g = d[(d.model == "gpt2") & (d.L == 128)]
    if len(g):
        per_tok = g.median_s.iloc[0] / 128
        put("EoneMsPerTok", per_tok * 1000)
        put("EoneGPTbw", 124.4e6 * 4 / per_tok / 1e9)
fc = RES / "e1_flop_check.txt"
if fc.exists():
    for line in fc.read_text().splitlines():
        if "diff" in line:
            name = "Bert" if line.startswith("bert") else "Gpt"
            put(f"EoneFlopDiff{name}", line.rsplit("diff", 1)[1].strip().rstrip("%"), "{}")

# ---------------------------------------------------------------- E2-E5
p = RES / "llm_summary.json"
if p.exists():
    s = json.loads(p.read_text())
    if "e2" in s:
        put("EtwoFracMin", 100 * s["e2"]["frac_of_prediction_min"], "{:.0f}")
        put("EtwoFracMax", 100 * s["e2"]["frac_of_prediction_max"], "{:.0f}")
        put("EtwoFracMed", 100 * s["e2"]["frac_of_prediction_median"], "{:.0f}")
        put("EtwoEffMax", s["e2"]["eff_GBps_max"])
        r2 = pd.DataFrame(s["e2"]["rows"])
        put("EtwoEffMin", r2.eff_GBps.min())
        put("EtwoN", len(r2), "{}")
    if "e2_threads" in s:
        t = pd.DataFrame(s["e2_threads"])
        best = t.loc[t.avg_ts.idxmax()]
        put("EtwoBestThreads", int(best.n_threads), "{}")
        put("EtwoBestEff", best.eff_GBps)
        put("EtwoOneEff", t.loc[t.n_threads.idxmin()].eff_GBps)
        put("EtwoAllEff", t.loc[t.n_threads.idxmax()].eff_GBps)
        put("EtwoAllThreads", int(t.n_threads.max()), "{}")
        put("EtwoAllDrop", 100 * (1 - t.loc[t.n_threads.idxmax()].avg_ts / best.avg_ts), "{:.0f}")
    if "e3" in s:
        e3 = pd.DataFrame(s["e3"])
        for size, S in (("0.5b", "S"), ("1.5b", "M")):
            for kind, K in (("decode", "Dec"), ("prefill", "Pre")):
                for fmt, F in (("F16", "Fsixteen"), ("Q8_0", "Qeight"), ("Q4_0", "Qfour"), ("Q4_K_M", "Qfourk")):
                    r = e3[(e3["size"] == size) & (e3.kind == kind) & (e3.fmt == fmt)]
                    if len(r):
                        put(f"Ethree{S}{K}{F}", r.speedup.iloc[0])
                        put(f"Ethree{S}{K}{F}Bytes", r.byte_ratio.iloc[0])
                        if kind == "decode":
                            put(f"Ethree{S}Eff{F}", r.eff_GBps.iloc[0])
                        else:
                            put(f"Ethree{S}Gflops{F}", r.GFLOPs.iloc[0], "{:.0f}")
                r = e3[(e3["size"] == size) & (e3.kind == kind)]
                if len(r):
                    put(f"Ethree{S}Base", r.baseline.iloc[0], "{}")
    if "e4_batched" in s:
        b = pd.DataFrame(s["e4_batched"])
        for fmt, F in (("Q4_0", "Qfour"), ("F16", "Fsixteen")):
            g = b[b.model.str.contains(fmt)].sort_values("pl")
            if len(g):
                put(f"Efour{F}One", g.speed_tg.iloc[0])
                put(f"Efour{F}Max", g.speed_tg.max())
                put(f"Efour{F}MaxB", int(g.loc[g.speed_tg.idxmax(), "pl"]), "{}")
                put(f"Efour{F}Gain", g.speed_tg.max() / g.speed_tg.iloc[0])
                put(f"Efour{F}Gflops", g.GFLOPs.max(), "{:.0f}")
                put(f"Efour{F}AI", g.AI.max(), "{:.0f}")
                # first batch where scaling falls below 50% of linear
                eff = g.speed_tg / (g.speed_tg.iloc[0] * g.pl)
                knee = g.pl[eff < 0.5]
                if len(knee):
                    put(f"Efour{F}Knee", int(knee.iloc[0]), "{}")
    if "e4_ubatch" in s:
        u = pd.DataFrame(s["e4_ubatch"])
        for fmt, F in (("Q4_0", "Qfour"), ("F16", "Fsixteen")):
            g = u[u.fmt == fmt]
            if len(g):
                put(f"Efour{F}PreGflops", g.GFLOPs.max(), "{:.0f}")
                put(f"Efour{F}PreFrac", 100 * g.GFLOPs.max() / e0["peak_fp32_GFLOPs"], "{:.0f}")
                put(f"Efour{F}UbOne", g.sort_values("n_ubatch").avg_ts.iloc[0])
    if "e5" in s:
        dec = pd.DataFrame(s["e5"]["decode"]).set_index("config")
        pre = pd.DataFrame(s["e5"]["prefill"]).set_index("config")
        names = {"P-cores (1 thread/core)": "Pone", "P-cores (2 threads/core)": "Ptwo",
                 "E-cores (4)": "Efourc", "E-cores (all)": "Eall", "P (1/core) + E": "PE",
                 "All logical CPUs": "All",
                 # macOS (run_e5_mac.sh)
                 "P-cores, 1 thread": "Pone", "P-cores, 2 threads": "Ptwo", "P-cores, 4 threads": "Pfour",
                 "E-cores, 1 thread": "Eone", "E-cores, 2 threads": "Etwo", "E-cores, 4 threads": "Efour",
                 "All 8 cores": "All"}
        for c, N in names.items():
            if c in dec.index:
                put(f"Efive{N}Dec", dec.loc[c, "avg_ts"])
                put(f"Efive{N}Bw", dec.loc[c, "eff_GBps"])
            if c in pre.index:
                put(f"Efive{N}Pre", pre.loc[c, "avg_ts"])
                put(f"Efive{N}Gflops", pre.loc[c, "GFLOPs"], "{:.0f}")

p = RES / "e5_membw.csv"
if p.exists():
    m = pd.read_csv(p).set_index("config")
    for c, N in (("P-cores, 1 thread", "Pone"), ("P-cores, 2 threads", "Ptwo"), ("P-cores, 4 threads", "Pfour"),
                 ("E-cores, 1 thread", "Eone"), ("E-cores, 2 threads", "Etwo"),
                 ("E-cores, 4 threads", "Efour"), ("All 8 cores", "All")):
        if c in m.index:
            put(f"Efive{N}Membw", m.loc[c, "best_GBps"])

# i7-1260P (Fiona's laptop) E0 numbers, kept as a second machine for comparison
p = RES / "i7-1260P" / "e0_summary.json"
if p.exists():
    i7 = json.loads(p.read_text())
    put("IsevenBW", i7["dram_read_GBps"])
    put("IsevenPeak", i7["peak_fp32_GFLOPs"], "{:.0f}")
    put("IsevenRidge", i7["ridge_point_FLOP_per_byte"])
if "peak_fp32_blas_GFLOPs" in e0:
    put("PeakBLAS", e0["peak_fp32_blas_GFLOPs"], "{:.0f}")
    put("AMXratio", e0["peak_fp32_blas_GFLOPs"] / e0["peak_fp32_GFLOPs"])

lines = ["% generated by analysis/make_numbers.py -- do not edit",
         r"\providecommand{\TBD}{\textcolor{red}{??}}"]
lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(out.items())]
(ROOT / "report").mkdir(exist_ok=True)
(ROOT / "report" / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"wrote report/numbers.tex ({len(out)} numbers)")
