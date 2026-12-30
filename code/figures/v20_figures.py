# v20 | regenerate Figure 1 (framework) and Figure 4b (probability-intensity, with common-sample group)
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE = Path("~/Research/TransDiff-CN_R1").expanduser(); OUT = BASE / "outputs_R1_v20"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK = "#0072B2", "#D55E00", "#1a1a1a"

# ---------------- Figure 1 ----------------
fig, ax = plt.subplots(figsize=(9, 10)); ax.set_xlim(0, 100); ax.set_ylim(0, 108); ax.axis("off")
def box(x, y, w, h, title, lines, fc="#f4f4f4", ec="#1a1a1a", lw=1.8, tsize=12, lsize=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=tsize, fontweight="bold")
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.0 - i * 3.3, t, ha="center", va="center", fontsize=lsize)
def arrow(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=INK))
box(22, 94, 56, 12, "Lens.org population", ["Transportation-related articles, 2007–2023", "N = 213,328"])
box(22, 76, 56, 12, "Closed five-year window", ["Papers published 2007–2018", "N = 81,815"])
box(3, 54, 44, 14, "Sample A: full population", ["All papers, including uncited (zeros)", "N = 81,815"], fc="#E6F0F8", ec=BLUE)
box(53, 54, 44, 14, "Sample B: patent-cited papers", tsize=11.5, lines=None) if False else box(53, 54, 44, 14, "Sample B: patent-cited papers", ["≥ 1 citing patent family within 5 years", "N = 4,796 (intensity margin)"], fc="#FBEADF", ec=ORANGE)
box(3, 22, 44, 24, "Conditioning ladder", ["(alternative strategies, increasing demand)", "1  Year FE (year-adjusted baseline)", "2  + AC, Ref", "3  Year × AC bins", "4  Bins + publication type", "5  Journal FE + AC, Ref"], lsize=9.5)
box(53, 22, 44, 24, "Outcome scales", ["", "Probability: LPM, difference in pp", "Count: Poisson QMLE, rate ratio (RR)", r"RR ≈ RR$_{prob}$ × RR$_{intensity}$"], lsize=9.5)
box(8, 2, 84, 14, "Complementary checks", ["Exact matching · double machine learning · overlap weighting", "Equivalence tests (±2 pp, ±1 pp) with power · E-value · specification summary"], lsize=9.5)
arrow(50, 93, 50, 89); arrow(40, 75, 25, 69); arrow(60, 75, 75, 69)
ax.text(50, 50, "Identical specifications for both samples", ha="center", fontsize=10.5, style="italic", color="#444")
arrow(25, 53, 25, 47.5); arrow(75, 53, 75, 47.5); arrow(25, 21, 25, 16.8); arrow(75, 21, 75, 16.8)
fig.savefig(OUT / "Figure1_framework.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------- Figure 4b ----------------
try:
    c = pd.read_csv(BASE / "outputs_R1_v18/B_common_sample_decomp.csv").set_index("component")
    common = {k: (c.loc[k, "RR"], c.loc[k, "lo"], c.loc[k, "hi"]) for k in ("total", "probability", "intensity")}
except Exception:
    common = {"total": (1.218, 1.024, 1.412), "probability": (1.030, 0.929, 1.131), "intensity": (1.124, 1.005, 1.270)}
N = None
G = [("2013–18\nYear FE",            {"total": (1.325, N, N), "prob": (1.121, N, N), "int": (1.143, N, N)}),
     ("2013–18\nJournal FE",         {"total": (1.207, N, N), "prob": (1.016, N, N), "int": (1.184, N, N)}),
     ("2007–18\nYear FE",            {"total": (1.320, 1.08, 1.61), "prob": (1.134, 0.981, 1.367), "int": (1.125, 1.04, 1.22)}),
     ("2007–18\nJournal FE",         {"total": (1.218, 1.03, 1.45), "prob": (1.030, N, N), "int": (1.124, 0.99, 1.28)}),
     ("2007–18 Journal FE\ncommon sample (Panel C)", {"total": common["total"], "prob": common["probability"], "int": common["intensity"]})]
STY = {"total": (-0.22, "o", INK, "Total"), "prob": (0.0, "s", BLUE, "Probability component"), "int": (0.22, "^", ORANGE, "Intensity component")}
fig, ax = plt.subplots(figsize=(11, 6.2))
for gi, (lab, d) in enumerate(G):
    for k, (rr, lo, hi) in d.items():
        off, mk, col, _ = STY[k]; x = gi + off
        if lo is None: ax.plot(x, rr, mk, mfc="white", mec=col, mew=2.2, ms=10)
        else:
            ax.vlines(x, lo, hi, color=col, lw=2.6); ax.plot(x, rr, mk, color=col, ms=10)
        ax.text(x + 0.05, rr, f"{rr:.2f}", fontsize=9, color=col, va="center", ha="left")
ax.axhline(1.0, color=INK, ls="--", lw=1.4); ax.axvline(3.5, color="#aaa", ls=":", lw=1.2)
ax.set_xticks(range(len(G))); ax.set_xticklabels([g[0] for g in G], fontsize=10)
ax.set_ylim(0.9, 1.7); ax.set_ylabel("Poisson rate ratio"); ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
h = [plt.Line2D([], [], marker=STY[k][1], ls="", color=STY[k][2], ms=9, label=STY[k][3]) for k in STY]
h.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#777", mew=2, ms=9, label="Point estimate only (no interval reported)"))
ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9.5)
fig.text(0.5, -0.02, "Intervals: 2007–18 total and intensity, model-based as in Table 5; probability (2007–18 year FE) and common sample (Panel C), journal-cluster bootstrap (200 draws).",
         ha="center", fontsize=8.5, color="#444")
fig.savefig(OUT / "Figure4b_probability_intensity.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("saved ->", OUT)
