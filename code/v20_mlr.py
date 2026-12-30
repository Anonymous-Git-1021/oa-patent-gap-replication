# v20 | Movement - Location - Resolution extensions (existing data only, exploratory)
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, pyfixest as pf
warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv
BASE = Path(os.environ.get("BASE", "~/Research/TransDiff-CN_R1")).expanduser()
OUT = BASE / "outputs_R1_v20"; OUT.mkdir(exist_ok=True)
SEED = 20261208; B = 30 if QUICK else 200
def save(df, name, title):
    print("\n========", title, "========"); print(df.round(3).to_string(index=False)); df.to_csv(OUT / name, index=False)

# ---------------- data (same definitions as v16) ----------------
pq = BASE / "data_R1/papers_unique.parquet"
U = pd.read_parquet(pq) if pq.exists() else pd.read_csv(BASE / "data_R1/papers_unique.csv.gz", low_memory=False)
U.columns = U.columns.str.strip()
U["year"] = pd.to_numeric(U["Publication Year"], errors="coerce"); U["cit"] = pd.to_numeric(U["Citing Patents Count"], errors="coerce")
U = U.dropna(subset=["year", "cit"]); U["year"] = U.year.astype(int); U = U[U.year.between(2007, 2023)].reset_index(drop=True)
U["oa"] = U["Is Open Access"].astype(str).str.lower().eq("true").astype(int)
U["lac"] = np.log1p(pd.to_numeric(U["Citing Works Count"], errors="coerce"))
refs = U["References"]
U["lref"] = np.log1p(pd.to_numeric(refs, errors="coerce")) if pd.api.types.is_numeric_dtype(refs) else np.log1p(refs.fillna("").astype(str).str.count(";") + 1)
U["jr"] = np.where(U["Source Title"].isna(), "NA_" + U.index.astype(str), U["Source Title"].astype(str))
U["pt"] = U["Publication Type"].fillna("NA").astype(str)
U["funded"] = U["Funding"].fillna("").astype(str).str.strip().ne("").astype(int)
Fm = pd.read_csv(BASE / "outputs_R1_v7/paper_family_links.csv.gz")
famcol = next((c for c in Fm.columns if "fam" in c.lower() and c != "paper_id"), None)
if famcol: Fm = Fm.drop_duplicates(["paper_id", famcol])
def wcount(d, k):
    f = Fm[(Fm.pri <= 2023) & (Fm.pri - Fm.py <= k) & (Fm.pri >= Fm.py)]
    return d["Lens ID"].astype(str).map(f.groupby("paper_id").size()).fillna(0).values
U["n5"] = wcount(U, 5); U["c5"] = (U.n5 >= 1).astype(int)
D = U.dropna(subset=["lac", "lref"]).copy()
D["ac_pct"] = D.groupby("year").lac.rank(pct=True)
D["ac_bin"] = pd.cut(D.ac_pct, [0, .1, .25, .5, .75, .9, .99, 1.0], labels=False, include_lowest=True)
D5 = D[D.year.between(2007, 2018)].copy().reset_index(drop=True)
print(f"N {len(D5):,} (expected 81,815) | patent-cited {int(D5.c5.sum()):,} (expected 4,796)")

SPECS = [("year FE", "", "year"), ("+ AC, Ref", "+ lac + lref", "year"), ("year x AC bins", "+ C(ac_bin)", "year"),
         ("bins + pub type", "+ C(ac_bin) + C(pt) + lac + lref", "year"), ("journal FE + AC, Ref", "+ lac + lref", "year + jr")]
def fit(d, y, x, form, fe, kind="lpm", vcov=None):
    f = f"{y} ~ {x} {form} | {fe}"; v = vcov or {"CRV1": "jr"}
    m = pf.fepois(f, data=d, vcov=v) if kind == "pois" else pf.feols(f, data=d, vcov=v)
    return float(m.coef()[x]), float(m.se()[x]), int(m._N)

def ladder(d, x, y="c5", n="n5"):
    """one row per rung: movement (pp), location (RR full vs patent-cited), resolution (min margin)"""
    rows = []
    for tag, form, fe in SPECS:
        try:
            c, se, N = fit(d, y, x, form, fe)
            rr = fit(d, n, x, form, fe, "pois")[0]; rri = fit(d[d[n] >= 1], n, x, form, fe, "pois")[0]
            base = d.loc[d[x] == 0, y].mean() * 100; mm = (abs(c) + 1.645 * se) * 100
            rows.append((x, tag, c * 100, (c - 1.96 * se) * 100, (c + 1.96 * se) * 100, np.exp(rr), np.exp(rri), mm, base, mm / base, N))
        except Exception as e: print("[skip]", x, tag, str(e)[:90])
    return pd.DataFrame(rows, columns=["label", "spec", "pp", "lo", "hi", "RR_full", "RR_cited", "min_margin_pp", "ref_base_pct", "margin_over_base", "N"])

# ---------------- M1. MLR profile: OA ----------------
save(ladder(D5, "oa"), "M1_profile_oa.csv", "M1. MLR profile, OA label")

# ---------------- M2. Gelbach decomposition of movement (order-invariant) ----------------
def demean(a, groups, tol=1e-9, itmax=2000):
    a = a.copy(); counts = [np.bincount(g) for g in groups]
    for _ in range(itmax):
        delta = 0.0
        for g, c in zip(groups, counts):
            m = np.bincount(g, weights=a) / c; a -= m[g]; delta = max(delta, np.abs(m).max())
        if delta < tol: break
    return a
def gelbach(year, jr, y, oa, lac, lref):
    V = [y, oa, lac, lref]; W = [demean(v, [year, jr]) for v in V]
    X = np.column_stack(W[1:]); b = np.linalg.lstsq(X, W[0], rcond=None)[0]; resid = W[0] - X @ b
    fe = y - resid - np.column_stack([oa, lac, lref]) @ b          # year FE + journal FE
    ox = demean(oa, [year]); slope = lambda v: float(ox @ demean(v, [year]) / (ox @ ox))
    base = slope(y)
    return np.array([base, b[0], b[1] * slope(lac), b[2] * slope(lref), slope(fe)]) * 100
S = D5[D5.groupby("jr").jr.transform("size") > 1].reset_index(drop=True)
code = lambda v: pd.factorize(v)[0]
arr = [S[c].to_numpy(float) for c in ("c5", "oa", "lac", "lref")]; yr = code(S.year); jr = code(S.jr)
pt = gelbach(yr, jr, *arr)
rng = np.random.default_rng(SEED); idx = [np.asarray(v) for v in S.groupby("jr").indices.values()]; bs = []
for _ in range(B):
    pick = rng.integers(0, len(idx), len(idx)); ii = np.concatenate([idx[p] for p in pick])
    lab = np.repeat(np.arange(len(pick)), [len(idx[p]) for p in pick])
    bs.append(gelbach(code(yr[ii]), lab, *[a[ii] for a in arr]))
bs = np.array(bs); moved = pt[0] - pt[1]; mbs = bs[:, 0] - bs[:, 1]
G = pd.DataFrame({"quantity": ["year-FE gap", "conditioned gap", "due to academic citations", "due to references", "due to journal"],
                  "pp": pt, "lo": np.percentile(bs, 2.5, axis=0), "hi": np.percentile(bs, 97.5, axis=0),
                  "share_of_movement": [np.nan, np.nan, *(pt[2:] / moved)],
                  "share_lo": [np.nan, np.nan, *np.percentile(bs[:, 2:] / mbs[:, None], 2.5, axis=0)],
                  "share_hi": [np.nan, np.nan, *np.percentile(bs[:, 2:] / mbs[:, None], 97.5, axis=0)]})
save(G, "M2_gelbach.csv", f"M2. Gelbach decomposition (N={len(S):,}; conditioned gap should be about 0.65)")
print("identity check: movement - sum(parts) =", round(float(moved - pt[2:].sum()), 6))

# ---------------- M3. Location along the count distribution ----------------
rows = []
for k in (1, 2, 3, 5):
    D5["yk"] = (D5.n5 >= k).astype(int)
    for tag, form, fe in (SPECS[0], SPECS[1], SPECS[4]):
        c, se, N = fit(D5, "yk", "oa", form, fe); base = D5.loc[D5.oa == 0, "yk"].mean()
        rows.append((k, tag, c * 100, (c - 1.96 * se) * 100, (c + 1.96 * se) * 100, base * 100, c / base, int(D5.yk.sum()), N))
save(pd.DataFrame(rows, columns=["families_at_least", "spec", "pp", "lo", "hi", "closed_base_pct", "relative_gap", "events", "N"]), "M3_thresholds.csv", "M3. Threshold profile P(n5 >= k)")

# ---------------- M4. Exposure profile with fixed cohorts 2007-2015 ----------------
C = D[D.year.between(2007, 2015)].copy(); rows = []
for k in range(1, 9):
    C["yk"] = (wcount(C, k) >= 1).astype(int)
    for tag, form, fe in (SPECS[0], SPECS[1], SPECS[4]):
        c, se, N = fit(C, "yk", "oa", form, fe); base = C.loc[C.oa == 0, "yk"].mean()
        rows.append((k, tag, c * 100, (c - 1.96 * se) * 100, (c + 1.96 * se) * 100, base * 100, c / base, N))
save(pd.DataFrame(rows, columns=["window_years", "spec", "pp", "lo", "hi", "closed_base_pct", "relative_gap", "N"]), "M4_exposure.csv", "M4. Exposure profile (same cohorts)")

# ---------------- M5. Second label: funding recorded ----------------
print("\nfunding-recorded share by cohort:"); print(D5.groupby("year").funded.mean().round(3).to_string())
save(ladder(D5, "funded"), "M5_profile_funded.csv", "M5. MLR profile, funding-recorded label")

# ---------------- M6. Subfields within the corpus ----------------
tok = D5["Fields of Study"].fillna("").astype(str).str.lower().apply(lambda s: {t.strip() for t in s.split(";") if t.strip()})
freq = pd.Series([t for s in tok for t in s]).value_counts()
rows = []
for field, n in freq.head(8).items():
    d = D5[tok.apply(lambda s: field in s)]
    if d.c5.sum() < 100: continue
    p = ladder(d, "oa")
    for _, r in p[p.spec.isin(["year FE", "+ AC, Ref", "journal FE + AC, Ref"])].iterrows():
        rows.append((field, len(d), int(d.c5.sum()), r.spec, r.pp, r.lo, r.hi, r.RR_full, r.RR_cited, r.min_margin_pp, r.margin_over_base))
save(pd.DataFrame(rows, columns=["field", "papers", "cited", "spec", "pp", "lo", "hi", "RR_full", "RR_cited", "min_margin_pp", "margin_over_base"]), "M6_subfields.csv", "M6. MLR profile by field tag (overlapping groups)")
print("\nDONE ->", OUT)
