import os, sys, shutil, hashlib
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = ["v28_curve.py", "list"]
src = (Path(os.environ["BASE"]) / "v28_curve.py").read_text()
exec(src[:src.index("cited = D5.c5")])          # same data, corpora and definitions as v28
OUT = base / "outputs_R1_v29"; NB = int(os.environ.get("NB", 1000))

# ---------------- A. rate ratio: full corpus minus patent-cited ----------------
C = D5[CORP["title_lexicon"]].reset_index(drop=True)
import statsmodels.api as sm
code = lambda s: pd.factorize(s, sort=True)[0]
yr, ac, pt = code(C.year), code(C.ac_bin.astype(int)), code(C.pt)
num = C[["lac", "lref"]].to_numpy(float); x = C.oa.to_numpy(float); n = C.n5.to_numpy(float)
RUNGS = {"Year FE": ([yr], False), "+ AC, Ref": ([yr], True), "Year x AC bins": ([yr, ac], False), "Bins + type, AC, Ref": ([yr, ac, pt], True)}
PREV = {"Year FE": (1.5154, 1.1148), "+ AC, Ref": (1.3606, 1.0667), "Year x AC bins": (1.3664, 1.0502), "Bins + type, AC, Ref": (1.5252, 1.1144)}

def design(k, w):
    """drop categories without any citing family (separated in Poisson), then build the design matrix"""
    cats, use_num = RUNGS[k]; keep = w > 0
    while True:
        old = keep.sum()
        for c in cats:
            events = np.bincount(c[keep], weights=(w * n)[keep], minlength=c.max() + 1); keep = keep & (events[c] > 0)
        if keep.sum() == old: break
    cols = [x[keep][:, None]]
    for j, c in enumerate(cats):
        d = (c[keep][:, None] == np.unique(c[keep])[None, :]).astype(float); cols.append(d if j == 0 else d[:, 1:])
    if use_num: cols.append(num[keep])
    return np.hstack(cols), n[keep], w[keep]

def pois(X, y, w):
    """weighted Poisson, Newton-Raphson with step halving; returns the first coefficient (log rate ratio)"""
    ll = lambda eta: np.sum(w * (y * eta - np.exp(np.minimum(eta, 50))))
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], np.full(len(y), np.log(np.average(y, weights=w))) * np.sqrt(w), rcond=None)[0]
    cur = ll(X @ b)
    for it in range(200):
        mu = np.exp(X @ b); g = X.T @ (w * (y - mu)); step = np.linalg.lstsq((X.T * (w * mu)) @ X, g, rcond=None)[0]
        if g @ step < 1e-9: return b[0]
        f = 1.0
        while ll(X @ (b + f * step)) < cur and f > 1e-6: f /= 2
        b = b + f * step; cur = ll(X @ b)
    raise RuntimeError("Poisson did not converge")

pos = n >= 1; one = np.ones(len(C))
print("\ncitation-bin events (validated corpus):"); print(C.groupby("ac_bin").n5.agg(["size", "sum"]).to_string())
def both(k, w): return pois(*design(k, w)), pois(*design(k, w * pos))
point = {k: both(k, one) for k in RUNGS}; chk = []
for k, (a, b) in point.items():
    for name, est, w, prev in (("full", a, one, PREV[k][0]), ("cited", b, one * pos, PREV[k][1])):
        X, y, wt = design(k, w)
        ref = sm.GLM(y, X, family=sm.families.Poisson(), freq_weights=wt).fit(maxiter=200, tol=1e-12).params[0]
        chk.append((k, name, np.exp(est), np.exp(ref), prev, "" if abs(np.exp(est) - prev) < 0.002 else "DIFFERS"))
K = pd.DataFrame(chk, columns=["spec", "sample", "this_script", "statsmodels", "previous_pyfixest", "flag"])
save(K, "A0_rr_check.csv", "A0. Rate ratio check by two solvers")
if not os.environ.get("SKIPCHECK") and (K.this_script - K.statsmodels).abs().max() > 0.002:
    raise SystemExit("solvers disagree: stop")
J = pd.factorize(C.jr)[0]; G_J = J.max() + 1; rng = np.random.default_rng(SEED)
bs = {k: np.empty((NB, 2)) for k in RUNGS}
for r in range(NB):
    w = np.bincount(rng.integers(0, G_J, G_J), minlength=G_J).astype(float)[J]
    for k in RUNGS: bs[k][r] = both(k, w)
    if (r + 1) % 100 == 0: print("bootstrap", r + 1, flush=True)
rows = []
for k in RUNGS:
    a, b = point[k]; lo, hi = np.percentile(bs[k][:, 0] - bs[k][:, 1], [2.5, 97.5])
    rows.append((k, np.exp(a), np.exp(b), np.exp(a - b), np.exp(lo), np.exp(hi), NB))
T = pd.DataFrame(rows, columns=["spec", "RR_full", "RR_cited", "ratio_full_over_cited", "lo", "hi", "draws"])
save(T, "A_rr_contrast.csv", "A. Full vs patent-cited rate ratio (ratio of 1 = no difference)")

# ---------------- B. delineation figure ----------------
R = pd.read_csv(base / "outputs_R1_v28/C_curve.csv")
ORDER = [("title, 1+ term", "Title, 1+ term (primary)"), ("title, 2+ terms", "Title, 2+ terms"),
         ("title+abstract, 1+ term", "Title or abstract, 1+"), ("title+abstract, 2+ terms", "Title or abstract, 2+"),
         ("title+abstract, 3+ terms", "Title or abstract, 3+"), ("transport journals", "Transport journals"), ("keyword (all)", "Keyword retrieval")]
ORDER += [(f"title rule without {g}", f"Title rule without {g}") for g in ("road", "rail", "air", "water", "logistics", "general")]
show = [("Year FE", "A. Year effects"), ("+ Citations, references", "B. + Citations, references"),
        ("Journal FE + citations, references", "C. Journal effects + citations, references")]
fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True, sharex=True); ypos = np.arange(len(ORDER))
for ax, (s, title) in zip(axes, show):
    d = R[R.spec == s].set_index("definition").loc[[k for k, _ in ORDER]]
    ax.axvspan(-2, 2, color="0.92"); ax.axvline(0, color="0.5", lw=.8); ax.axhline(6.5, color="0.6", lw=.6, ls=":")
    for i, (pp, lo, hi) in enumerate(zip(d.pp, d.lo, d.hi)):
        ax.errorbar(pp, i, xerr=[[pp - lo], [hi - pp]], fmt="o", color="black", mfc="black" if i == 0 else "white", capsize=2)
    ax.set_title(title, fontsize=9); ax.set_xlabel("OA minus closed (points)", fontsize=9)
axes[0].set_yticks(ypos, [v for _, v in ORDER], fontsize=9); axes[0].invert_yaxis(); fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(OUT / f"Figure1_delineation.{e}", dpi=600, bbox_inches="tight")

# ---------------- C. validation of alternative definitions + corpus descriptives ----------------
rd = lambda p: pd.read_csv(base / p).astype({"Lens ID": str})
v = rd("outputs_R1_v24/V_coder1.csv")[["Lens ID", "in_scope"]].merge(rd("outputs_R1_v24/V_key.csv"), on="Lens ID")
t = CORP["title_lexicon"]
v["w"] = v.selected.map({1: t.sum(), 0: (~t).sum()}) / v.selected.map(v.selected.value_counts())
ids = D5["Lens ID"].astype(str).values; rows = []
for name in ("title, 1+ term", "title, 2+ terms", "title+abstract, 1+ term", "title+abstract, 2+ terms", "title+abstract, 3+ terms", "transport journals"):
    hit = v["Lens ID"].map(pd.Series(DEF[name], index=ids)).astype(bool); p1 = v.in_scope == 1; tp = v.w[hit & p1].sum()
    rows.append((name, tp / v.w[hit].sum(), tp / v.w[p1].sum(), int(hit.sum())))
save(pd.DataFrame(rows, columns=["definition", "precision", "recall", "labelled_selected"]), "B_validation.csv", "C1. Precision and recall")
save(C.groupby(["year", "oa"]).c5.agg(["size", "sum"]).reset_index(), "C_descriptives.csv", "C2. Validated corpus by year and OA")

# ---------------- D. release package ----------------
REL = OUT / "release"; shutil.rmtree(REL, ignore_errors=True); shutil.copytree(base / "outputs_R1_v26/release", REL)
def add(rel, folder):
    p = base / rel
    if not p.exists(): print("MISSING:", rel); return
    (REL / folder).mkdir(exist_ok=True); shutil.copy(p, REL / folder / p.name)
for f in ("v20_mlr.py", "v22_refine.py", "v24_validate.py", "v25_final.py", "v26_release.py", "v27_fields.py", "v28_curve.py", "v29_final.py"): add(f, "code")
for f in ("v25/A_jfe_by_scope.csv", "v25/B_thresholds.csv", "v25/C_gelbach.csv", "v25/D_funded.csv", "v25/E_funded_jfe.csv",
          "v27/A_field_interactions.csv", "v28/A_definitions.csv", "v28/B_transport_journals.csv", "v28/C_curve.csv",
          "v29/A0_rr_check.csv", "v29/A_rr_contrast.csv", "v29/B_validation.csv", "v29/C_descriptives.csv", "v29/Figure1_delineation.pdf"): add("outputs_R1_" + f, "results")
(REL / "README.md").write_text("""# Replication package
Order: v20 (data definitions), v22 (term rules), v24 (validation), v25 (validated-corpus analyses), v26 (corpus contrasts),
v27 (field contrasts), v28 (delineation curve), v29 (rate-ratio contrast, figure, validation, descriptives).
Raw Lens records are not redistributed; records are identified by Lens ID. Scripts also need data_R1/papers_unique and
outputs_R1_v7/paper_family_links.csv.gz, built from a Lens export. The classifier in v22 and the first two labelling
rounds were not retained (low inter-round agreement).
""")
(REL / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(REL).as_posix()}\n"
    for p in sorted(REL.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"))
shutil.make_archive(str(OUT / "replication_package"), "zip", REL)
print("\nDONE ->", OUT)
