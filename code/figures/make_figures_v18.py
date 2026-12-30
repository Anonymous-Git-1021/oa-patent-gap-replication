import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import MaxNLocator, FixedLocator, FixedFormatter

BASE = Path("~/Research/TransDiff-CN_R1").expanduser()
OUT = BASE / "figures_v18"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
def save(fig, name): fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig); print("saved", name)

# ---------- Fig 3: ladder (pp) ----------
pooled = [("Year FE (baseline)", 3.36, 2.00, 4.73), ("+ AC, Ref", 0.13, -1.16, 1.41), ("Year × AC bins", 0.68, -0.53, 1.89),
          ("Bins + publication type", 1.10, -0.14, 2.34), ("Journal FE + AC, Ref", 0.65, -0.42, 1.72),
          ("Exact matching", 0.14, -1.73, 2.04), ("DML, excl. AC", 1.63, 0.81, 2.44), ("DML, incl. AC", 0.77, 0.03, 1.51),
          ("DML + funding/authors, excl. AC", 1.33, 0.51, 2.16), ("DML + funding/authors, incl. AC", 0.64, -0.12, 1.40)]
period = [("2007–12: + AC, Ref", 0.12, -1.00, 1.24), ("2007–12: bins + type", 0.63, -0.46, 1.73), ("2007–12: journal FE", 1.26, -0.91, 3.42),
          ("2013–18: + AC, Ref", 0.37, -1.12, 1.87), ("2013–18: bins + type", 1.63, 0.20, 3.06), ("2013–18: journal FE", 0.54, -0.69, 1.77)]
def forest(ax, rows, title, xlim, band=True):
    n = len(rows)
    for i, (lab, e, lo, hi) in enumerate(rows):
        y = n - 1 - i; ax.plot([lo, hi], [y, y], "k-", lw=1.3); ax.plot([lo, lo], [y-.12, y+.12], "k-", lw=1.3); ax.plot([hi, hi], [y-.12, y+.12], "k-", lw=1.3); ax.plot(e, y, "ko", ms=5)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.axvline(0, color="k", lw=1)
    if band: ax.axvspan(-2, 2, color="0.92", zorder=0)
    ax.set_xlim(*xlim); ax.set_title(title); ax.set_xlabel("OA–closed difference (percentage points)"); ax.grid(axis="x", color="0.88", lw=.7)
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.15, 1]})
forest(a, pooled, "(a) Pooled sample, 2007–2018", (-2.6, 5.2)); forest(b, period, "(b) Period-specific estimates", (-2.6, 4.2))
fig.suptitle("OA–closed difference in five-year patent-family citation probability", fontweight="bold"); fig.tight_layout(); save(fig, "Figure3_conditioning_ladder.png")

# ---------- Fig 4a: count-scale ladder ----------
labs = ["Year FE", "+ AC, Ref", "Year × AC bins", "Bins + type", "Journal FE + AC, Ref"]
pop = [(2.30, 1.74, 3.05), (1.32, 1.08, 1.61), (1.44, 1.17, 1.77), (1.45, 1.17, 1.79), (1.22, 1.03, 1.45)]
pc = [(1.29, 1.16, 1.42), (1.13, 1.04, 1.22), (1.14, 1.06, 1.24), (1.17, 1.07, 1.28), (1.12, 0.99, 1.28)]
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, d, t in ((axs[0], pop, "Full population"), (axs[1], pc, "Patent-cited papers (n ≥ 1)")):
    for i, (e, lo, hi) in enumerate(d):
        y = len(d) - 1 - i; ax.plot([lo, hi], [y, y], "k-", lw=1.3); ax.plot([lo, lo], [y-.12, y+.12], "k-", lw=1.3); ax.plot([hi, hi], [y-.12, y+.12], "k-", lw=1.3); ax.plot(e, y, "ko", ms=5)
    ax.set_xscale("log"); ax.axvline(1, color="0.35", ls="--", lw=1); ax.set_xlim(.9, 3.4)
    ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3])); ax.xaxis.set_major_formatter(FixedFormatter(["1", "1.5", "2", "3"])); ax.xaxis.set_minor_locator(FixedLocator([])); ax.grid(axis="x", color="0.88")
    ax.set_title(t); ax.set_xlabel("Poisson rate ratio (log scale)")
axs[0].set_yticks(range(5)); axs[0].set_yticklabels(labs[::-1])
fig.suptitle("Count-scale OA associations across the conditioning ladder", fontweight="bold"); fig.tight_layout(); save(fig, "Figure4a_count_scale_ladder.png")

# ---------- Fig 4b: probability–intensity ----------
cols = ["2013–18\nYear FE", "2013–18\nJournal FE", "2007–18\nYear FE", "2007–18\nJournal FE"]
tot = [(1.325, None), (1.207, None), (1.320, (1.08, 1.61)), (1.218, (1.03, 1.45))]
prob = [(1.121, None), (1.016, None), (1.134, (0.98, 1.37)), (1.030, None)]
inten = [(1.143, None), (1.184, None), (1.125, (1.04, 1.22)), (1.124, (0.99, 1.28))]
fig, ax = plt.subplots(figsize=(11, 5.6))
for series, off, mk, lab in ((tot, -.22, "o", "Total"), (prob, 0, "s", "Probability"), (inten, .22, "^", "Intensity")):
    for i, (e, ci) in enumerate(series):
        x = i + off
        if ci: ax.plot([x, x], ci, "k-", lw=1.3); ax.plot([x-.03, x+.03], [ci[0]]*2, "k-", lw=1.3); ax.plot([x-.03, x+.03], [ci[1]]*2, "k-", lw=1.3)
    ax.plot([i + off for i in range(4)], [s[0] for s in series], mk, color="k", ls="none", ms=7, label=lab)
ax.axhline(1, color="0.4", ls="--", lw=1); ax.set_xticks(range(4)); ax.set_xticklabels(cols); ax.set_ylim(.9, 1.7); ax.set_ylabel("Poisson rate ratio"); ax.grid(axis="y", color="0.88")
ax.set_title("Total rate ratio and probability–intensity components")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False)
fig.text(.01, -.02, "Intervals only where reported. Total and intensity: model-based (Table 5); probability: journal-cluster bootstrap. Other markers: point estimates.", fontsize=8.5, style="italic")
fig.tight_layout(); save(fig, "Figure4b_probability_intensity.png")

# ---------- Fig S1: AC deciles ----------
dec = [-0.12, 0.08, 0.14, 1.04, 1.01, 0.95, 2.41, 1.78, 2.09, 3.19]
fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(range(10), dec, facecolor="white", edgecolor="k"); ax.axhline(0, color="k", lw=1)
ax.set_xticks(range(10)); ax.set_xlabel("Academic-citation decile (within year)"); ax.set_ylabel("Mean conditional estimate (pp)")
ax.set_title("Causal forest: mean conditional estimate by decile (exploratory)")
for i, v in enumerate(dec): ax.text(i, v + (.08 if v >= 0 else -.25), f"{v:.2f}", ha="center", fontsize=8)
fig.tight_layout(); save(fig, "FigureS1_grf_deciles.png")

# ---------- Fig S3: interaction ----------
it = [("Year FE", -2.53, -4.28, -0.78), ("+ AC, Ref", 1.98, 0.39, 3.56), ("Bins + publication type", 2.34, 0.87, 3.82), ("Journal FE + AC, Ref", -0.40, -1.71, 0.92)]
fig, ax = plt.subplots(figsize=(7, 3.6)); forest(ax, it, "OA × late-period interaction (2013–18 vs 2007–12)", (-5, 4.5), band=False)
ax.set_xlabel("Interaction coefficient (percentage points)"); fig.tight_layout(); save(fig, "FigureS3_interaction.png")

# ---------- Fig 2: from data ----------
try:
    pq = BASE / "data_R1/papers_unique.parquet"
    U = pd.read_parquet(pq) if pq.exists() else pd.read_csv(BASE / "data_R1/papers_unique.csv.gz", low_memory=False)
    U.columns = U.columns.str.strip(); U["year"] = pd.to_numeric(U["Publication Year"], errors="coerce"); U["cit"] = pd.to_numeric(U["Citing Patents Count"], errors="coerce")
    U = U.dropna(subset=["year", "cit"]); U["year"] = U.year.astype(int); U = U[U.year.between(2007, 2023)]
    U["oa"] = U["Is Open Access"].astype(str).str.lower().eq("true"); U["cited"] = (U.cit >= 1)
    share = U.groupby("year").oa.mean() * 100; ct = U.groupby(["year", "oa"]).cited.mean().unstack() * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    a.bar(share.index, share.values, facecolor="white", edgecolor="k", hatch=None)
    for p, y in zip(a.patches, share.index):
        if y > 2018: p.set_hatch("///")
    a.set_title("(a) OA-classified share by publication year"); a.set_ylabel("OA share (%)"); a.set_xlabel("Publication year")
    b.plot(ct.index, ct[True], "k-o", ms=4, label="OA"); b.plot(ct.index, ct[False], "k--s", ms=4, label="Closed")
    b.set_title("(b) Cumulative patent-cited share at extraction"); b.set_ylabel("Cited by ≥1 patent (%)"); b.set_xlabel("Publication year"); b.legend(frameon=False)
    for ax in (a, b): ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.set_xticks(range(2007, 2024, 2)); ax.grid(axis="y", color="0.88")
    fig.tight_layout(); save(fig, "Figure2_oa_share_cited_share.png")
except Exception as e: print("[Fig 2 skipped]", str(e)[:120])
print("DONE ->", OUT)
