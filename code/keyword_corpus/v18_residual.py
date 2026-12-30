# v18 | residual analyses: nested ladder, common-sample decomposition, APE, overlap weights, equivalence power
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, pyfixest as pf
from scipy import stats
warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv
BASE = Path("~/Research/TransDiff-CN_R1").expanduser(); OUT = BASE / "outputs_R1_v18"; OUT.mkdir(exist_ok=True)
SEED = 20261208; B = 30 if QUICK else 200
def sect(t): print("\n" + "=" * 8, t, "=" * 8)

# ---- data (identical to v16, corrected window) ----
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
TR = (r"transport|traffic|railway|\brail\b|vehicle|\broads?\b|highway|logistic|shipping|aviation|airport|"
      r"\bports?\b|freight|transit|pavement|automotive|driving|maritime|mobility|intermodal")
U["tag"] = U["Fields of Study"].fillna("").astype(str).str.lower().str.contains(TR, regex=True).astype(int)
Fm = pd.read_csv(BASE / "outputs_R1_v7/paper_family_links.csv.gz")
famcol = next((c for c in Fm.columns if "fam" in c.lower() and c != "paper_id"), None)
if famcol: Fm = Fm.drop_duplicates(["paper_id", famcol])
f = Fm[(Fm.pri <= 2023) & ((Fm.pri - Fm.py) <= 5) & (Fm.pri >= Fm.py)]
U["n5"] = U["Lens ID"].astype(str).map(f.groupby("paper_id").size()).fillna(0).values; U["c5"] = (U.n5 >= 1).astype(int)
D = U.dropna(subset=["lac", "lref"]).copy()
D["ac_pct"] = D.groupby("year").lac.rank(pct=True)
D["ac_bin"] = pd.cut(D.ac_pct, [0, .1, .25, .5, .75, .9, .99, 1.0], labels=False, include_lowest=True)
D5 = D[D.year.between(2007, 2018)].copy().reset_index(drop=True); PC = D5[D5.n5 >= 1]
def fit(data, y, form, fe, kind, w=None):
    fm = f"{y} ~ oa {form} | {fe}"; kw = dict(data=data, vcov={"CRV1": "jr"})
    if w: kw["weights"] = w
    m = pf.fepois(fm, **kw) if kind == "pois" else pf.feols(fm, **kw)
    return float(m.coef()["oa"]), float(m.se()["oa"]), int(m._N)

# ---- A. strictly nested ladder ----
sect("A. Strictly nested ladder (each rung adds to the previous one)")
NEST = [("N1 year FE", "", "year"),
        ("N2 + year x AC bins", "+ C(ac_bin)", "year"),
        ("N3 + continuous AC, Ref", "+ C(ac_bin) + lac + lref", "year"),
        ("N4 + publication type", "+ C(ac_bin) + C(pt) + lac + lref", "year"),
        ("N5 + journal FE", "+ C(ac_bin) + C(pt) + lac + lref", "year + jr")]
rows = []
for tag, form, fe in NEST:
    c1, s1, n1 = fit(D5, "c5", form, fe, "lpm"); c2, s2, n2 = fit(D5, "n5", form, fe, "pois"); c3, s3, n3 = fit(PC, "n5", form, fe, "pois")
    rows.append((tag, c1 * 100, (c1 - 1.96 * s1) * 100, (c1 + 1.96 * s1) * 100, np.exp(c2), np.exp(c2 - 1.96 * s2), np.exp(c2 + 1.96 * s2), np.exp(c3), np.exp(c3 - 1.96 * s3), np.exp(c3 + 1.96 * s3), n1, n2, n3))
A = pd.DataFrame(rows, columns=["rung", "lpm_pp", "lpm_lo", "lpm_hi", "pop_RR", "pop_lo", "pop_hi", "pc_RR", "pc_lo", "pc_hi", "N_lpm", "N_pop", "N_pc"])
print(A.round(2).to_string(index=False)); A.to_csv(OUT / "A_nested_ladder.csv", index=False)

# ---- B. common-sample decomposition with journal FE ----
sect("B. Probability-intensity decomposition on one common set of journals (journal FE + AC, Ref)")
R = D5[D5.groupby("jr").n5.transform("sum") > 0].copy()
def three(s):
    mt = pf.fepois("n5 ~ oa + lac + lref | year + jr", data=s, vcov="iid"); mp = pf.fepois("c5 ~ oa + lac + lref | year + jr", data=s, vcov="iid")
    mi = pf.fepois("n5 ~ oa + lac + lref | year + jr", data=s[s.n5 >= 1], vcov="iid")
    return np.array([float(m.coef()["oa"]) for m in (mt, mp, mi)])
pt = three(R); rng = np.random.default_rng(SEED + 5)
idx = [np.array(v) for v in R.groupby("jr").indices.values()]; bs = []
for _ in range(B):
    pick = rng.integers(0, len(idx), len(idx)); ii = np.concatenate([idx[p] for p in pick])
    lab = np.repeat(np.arange(len(pick)), [len(idx[p]) for p in pick]); s = R.iloc[ii].copy(); s["jr"] = lab
    try: bs.append(three(s))
    except Exception: pass
bs = np.array(bs); gap = bs[:, 0] - bs[:, 1] - bs[:, 2]
Bt = pd.DataFrame({"component": ["total", "probability", "intensity", "total/(prob x int)"], "RR": [*np.exp(pt), np.exp(pt[0] - pt[1] - pt[2])],
                   "lo": [*np.exp(np.percentile(bs, 2.5, axis=0)), np.exp(np.percentile(gap, 2.5))], "hi": [*np.exp(np.percentile(bs, 97.5, axis=0)), np.exp(np.percentile(gap, 97.5))]})
print(f"N papers {len(R):,}, journals {R.jr.nunique():,}, bootstrap ok {len(bs)}/{B}"); print(Bt.round(3).to_string(index=False)); Bt.to_csv(OUT / "B_common_sample_decomp.csv", index=False)

# ---- C. Poisson average partial effect in pp (year FE + controls) ----
sect("C. Poisson average partial effect on OA papers (pp) vs Equation 4")
import statsmodels.api as sm, patsy
X = patsy.dmatrix("oa + lac + lref + C(year)", D5, return_type="dataframe")
g = sm.GLM(D5.c5.values, X, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D5.jr)[0]})
b = g.params["oa"]; mu1 = np.exp(X.values @ g.params.values)[D5.oa.values == 1]; ape = float(np.mean(mu1 * (1 - np.exp(-b))) * 100)
p0 = D5[D5.oa == 0].c5.mean(); print(f"RR {np.exp(b):.3f} | APE on treated {ape:.2f} pp | Eq.4 implied {p0 * (np.exp(b) - 1) * 100:.2f} pp | LPM year FE + controls 0.13 pp (Table 4)")
pd.DataFrame([dict(RR=np.exp(b), ape_pp=ape, eq4_pp=p0 * (np.exp(b) - 1) * 100)]).to_csv(OUT / "C_ape.csv", index=False)

# ---- D. overlap weighting ----
sect("D. Overlap-weighted estimate and covariate balance")
from sklearn.ensemble import HistGradientBoostingClassifier
Z = pd.concat([pd.get_dummies(D5.year, prefix="y", dtype=float), pd.get_dummies(D5.pt, prefix="t", dtype=float), D5[["lac", "lref", "tag"]]], axis=1)
ps = HistGradientBoostingClassifier(max_iter=150, random_state=SEED).fit(Z.values, D5.oa.values).predict_proba(Z.values)[:, 1]
ps = np.clip(ps, 0.01, 0.99); D5["w_ov"] = np.where(D5.oa == 1, 1 - ps, ps)
def smd(v, w=None):
    w = np.ones(len(v)) if w is None else w; t = D5.oa.values == 1
    m1, m0 = np.average(v[t], weights=w[t]), np.average(v[~t], weights=w[~t]); return (m1 - m0) / np.sqrt((v[t].var() + v[~t].var()) / 2)
bal = pd.DataFrame([(c, smd(D5[c].values), smd(D5[c].values, D5.w_ov.values)) for c in ("lac", "lref", "tag", "year")], columns=["covariate", "SMD raw", "SMD overlap-weighted"])
print(bal.round(3).to_string(index=False)); bal.to_csv(OUT / "D_balance.csv", index=False)
c, s, n = fit(D5, "c5", "", "year", "lpm", w="w_ov"); cj, sj, nj = fit(D5, "c5", "", "year + jr", "lpm", w="w_ov")
Dw = pd.DataFrame([("overlap-weighted, year FE", c * 100, (c - 1.96 * s) * 100, (c + 1.96 * s) * 100), ("overlap-weighted, year + journal FE", cj * 100, (cj - 1.96 * sj) * 100, (cj + 1.96 * sj) * 100)], columns=["estimator", "pp", "lo", "hi"])
print(Dw.round(2).to_string(index=False)); Dw.to_csv(OUT / "D_overlap.csv", index=False)

# ---- E. equivalence power and required sample ----
sect("E. TOST power at the observed SE and sample needed for 80% power (true difference = 0 or 0.5 pp)")
z = stats.norm.ppf(0.95)
def power(delta, se, m): return max(0.0, stats.norm.cdf((m - delta) / se - z) + stats.norm.cdf((m + delta) / se - z) - 1)
def se_needed(delta, m, target=0.8):
    lo, hi = 1e-3, m
    for _ in range(60):
        mid = (lo + hi) / 2
        if power(delta, mid, m) > target: lo = mid
        else: hi = mid
    return lo
SEs = {"year FE": 0.697, "+ AC, Ref": 0.655, "year x AC bins": 0.617, "bins + pub type": 0.632, "journal FE + AC, Ref": 0.544}
rows = []
for k, se in SEs.items():
    for m in (2.0, 1.0):
        for dlt in (0.0, 0.5):
            if dlt >= m: continue
            need = se_needed(dlt, m); rows.append((k, se, m, dlt, power(dlt, se, m), need, (se / need) ** 2))
E = pd.DataFrame(rows, columns=["spec", "SE_pp", "margin_pp", "true_diff_pp", "power_now", "SE_needed", "sample_multiplier"]); print(E.round(2).to_string(index=False)); E.to_csv(OUT / "E_equiv_power.csv", index=False)
print("\nOutputs ->", OUT)
