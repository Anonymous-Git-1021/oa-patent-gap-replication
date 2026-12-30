# v16 | verification + supplement fill + extra checks (corrected window)
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, pyfixest as pf
from scipy import stats
warnings.filterwarnings("ignore")

QUICK = "--quick" in sys.argv
BASE = Path("~/Research/TransDiff-CN_R1").expanduser()
OUT = BASE / "outputs_R1_v16"; OUT.mkdir(exist_ok=True)
V15 = BASE / "outputs_R1_v15"
SEED = 20261208
B_JOINT, B_ZTP, B_MATCH, B_PERM = (30, 30, 100, 200) if QUICK else (200, 200, 300, 1000)
RUN_GRF, RUN_SPEC = (not QUICK), (not QUICK)
REPORT = []
def chk(name, got, exp, tol=0.006):
    REPORT.append((name, round(float(got), 4), exp, "PASS" if abs(got - exp) <= tol else "CHECK"))
def sect(t): print("\n" + "=" * 8, t, "=" * 8)
def tost(c, se, d): return max(1 - stats.norm.cdf((c + d) / se), stats.norm.cdf((c - d) / se))
def tost_log(c, se, lo, hi): return max(1 - stats.norm.cdf((c - np.log(lo)) / se), stats.norm.cdf((c - np.log(hi)) / se))
def evalue(rr): rr = 1 / rr if rr < 1 else rr; return rr + np.sqrt(rr * (rr - 1))

# ---------------- 0. data (corrected window: priority year >= publication year) ----------------
pq = BASE / "data_R1/papers_unique.parquet"
U = pd.read_parquet(pq) if pq.exists() else pd.read_csv(BASE / "data_R1/papers_unique.csv.gz", low_memory=False)
U.columns = U.columns.str.strip()
U["year"] = pd.to_numeric(U["Publication Year"], errors="coerce"); U["cit"] = pd.to_numeric(U["Citing Patents Count"], errors="coerce")
U = U.dropna(subset=["year", "cit"]); U["year"] = U.year.astype(int); U = U[U.year.between(2007, 2023)].reset_index(drop=True)
U["oa"] = U["Is Open Access"].astype(str).str.lower().eq("true").astype(int)
U["col"] = U["Open Access Colour"].fillna("closed")
U["lac"] = np.log1p(pd.to_numeric(U["Citing Works Count"], errors="coerce"))
refs = U["References"]
U["lref"] = np.log1p(pd.to_numeric(refs, errors="coerce")) if pd.api.types.is_numeric_dtype(refs) else np.log1p(refs.fillna("").astype(str).str.count(";") + 1)
U["jr_missing"] = U["Source Title"].isna()
U["jr"] = np.where(U["jr_missing"], "NA_" + U.index.astype(str), U["Source Title"].astype(str))
U["pt"] = U["Publication Type"].fillna("NA").astype(str)
TR = (r"transport|traffic|railway|\brail\b|vehicle|\broads?\b|highway|logistic|shipping|aviation|airport|"
      r"\bports?\b|freight|transit|pavement|automotive|driving|maritime|mobility|intermodal")
U["tag"] = U["Fields of Study"].fillna("").astype(str).str.lower().str.contains(TR, regex=True)
Fm = pd.read_csv(BASE / "outputs_R1_v7/paper_family_links.csv.gz")
famcol = next((c for c in Fm.columns if "fam" in c.lower() and c != "paper_id"), None)
if famcol: Fm = Fm.drop_duplicates(["paper_id", famcol])
ids = U["Lens ID"].astype(str)
def wcount(k):
    f = Fm[(Fm.pri <= 2023) & ((Fm.pri - Fm.py) <= k) & (Fm.pri >= Fm.py)]
    return ids.map(f.groupby("paper_id").size()).fillna(0).values
U["n5"] = wcount(5); U["n3"] = wcount(3); U["c5"] = (U.n5 >= 1).astype(int); U["c3"] = (U.n3 >= 1).astype(int)
D = U.dropna(subset=["lac", "lref"]).copy()
D["ac_pct"] = D.groupby("year").lac.rank(pct=True)
D["ac_bin"] = pd.cut(D.ac_pct, [0, .1, .25, .5, .75, .9, .99, 1.0], labels=False, include_lowest=True)
D["ac_dec"] = pd.cut(D.ac_pct, np.linspace(0, 1, 11), labels=False, include_lowest=True)
D5 = D[D.year.between(2007, 2018)].copy().reset_index(drop=True)
PC = D5[D5.n5 >= 1]
PER = {"2007-12": (2007, 2012), "2013-18": (2013, 2018), "2007-18": (2007, 2018)}
SPECS = [("year FE", "", "year"), ("+ AC, Ref", "+ lac + lref", "year"), ("year x AC bins", "", "year + ac_bin"),
         ("bins + pub type", "+ lac + lref", "year + ac_bin + pt"), ("journal FE + AC, Ref", "+ lac + lref", "year + jr")]
def fit(data, y, form, fe, kind, vcov=None):
    f = f"{y} ~ oa {form} | {fe}"; v = vcov or {"CRV1": "jr"}
    m = pf.fepois(f, data=data, vcov=v) if kind == "pois" else pf.feols(f, data=data, vcov=v)
    return m, float(m.coef()["oa"]), float(m.se()["oa"])
chk("N analysis sample", len(D5), 81815, 0); chk("N patent-cited (5y)", len(PC), 4796, 0)
chk("raw pooled gap, pp", (D5[D5.oa == 1].c5.mean() - D5[D5.oa == 0].c5.mean()) * 100, 5.3, 0.06)
chk("missing-journal papers", int(D5.jr_missing.sum()), 2266, 0)

# ---------------- 1. ladder + verification (Table 4) ----------------
sect("1. Ladder (2007-18)")
EXP_LPM = [3.36, 0.13, 0.68, 1.10, 0.65]; EXP_POP = [2.30, 1.32, 1.44, 1.45, 1.22]; EXP_PC = [1.29, 1.13, 1.14, 1.17, 1.12]
rows = []
for i, (tag, form, fe) in enumerate(SPECS):
    m1, c1, s1 = fit(D5, "c5", form, fe, "lpm"); m2, c2, s2 = fit(D5, "n5", form, fe, "pois"); m3, c3_, s3 = fit(PC, "n5", form, fe, "pois")
    rows.append((tag, c1 * 100, s1 * 100, np.exp(c2), c2, s2, np.exp(c3_), c3_, s3, int(m1._N), int(m2._N), int(m3._N)))
    chk(f"LPM pp | {tag}", c1 * 100, EXP_LPM[i]); chk(f"Pop RR | {tag}", np.exp(c2), EXP_POP[i]); chk(f"Patent-cited RR | {tag}", np.exp(c3_), EXP_PC[i])
LAD = pd.DataFrame(rows, columns=["spec", "lpm_pp", "lpm_se_pp", "pop_RR", "pop_c", "pop_se", "pc_RR", "pc_c", "pc_se", "N_lpm", "N_pop", "N_pc"])
print(LAD.round(3).to_string(index=False)); LAD.to_csv(OUT / "ladder_check.csv", index=False)
r5 = LAD.iloc[4]; lo5 = np.exp(r5.pop_c - 1.96 * r5.pop_se)
chk("E-value point", evalue(r5.pop_RR), 1.73); chk("E-value lower CI", evalue(lo5) if lo5 > 1 else 1.0, 1.19)
yy = D5.groupby(["year", "oa"]).c5.mean().unstack() * 100
chk("closed 2007 %", yy.loc[2007, 0], 0.9, .06); chk("closed 2018 %", yy.loc[2018, 0], 8.9, .06)
chk("OA 2007 %", yy.loc[2007, 1], 4.3, .06); chk("OA 2018 %", yy.loc[2018, 1], 10.7, .06)

# ---------------- 2. Table 7 / S4: period-specific LPM + TOST ----------------
sect("2. Period-specific LPM and TOST (Table 7, S4)")
EXP7 = {("2007-12", 1): (0.12, 0.57), ("2007-12", 3): (0.63, 0.56), ("2007-12", 4): (1.26, 1.10),
        ("2013-18", 1): (0.37, 0.76), ("2013-18", 3): (1.63, 0.73), ("2013-18", 4): (0.54, 0.63)}
rows = []
for (pn, k), (e_c, e_se) in EXP7.items():
    a, b = PER[pn]; tag, form, fe = SPECS[k]; m, c, se = fit(D5[D5.year.between(a, b)], "c5", form, fe, "lpm"); c *= 100; se *= 100
    rows.append((pn, tag, c, se, c - 1.96 * se, c + 1.96 * se, tost(c, se, 2), tost(c, se, 1)))
    chk(f"S4 est {pn} {tag}", c, e_c); chk(f"S4 SE {pn} {tag}", se, e_se)
S4 = pd.DataFrame(rows, columns=["period", "spec", "pp", "se", "lo", "hi", "p_TOST_2pp", "p_TOST_1pp"]); print(S4.round(3).to_string(index=False)); S4.to_csv(OUT / "S4_period_tost.csv", index=False)
chk("# equivalent within +-2pp (of 6)", int((S4.p_TOST_2pp < .05).sum()), 4, 0); chk("# equivalent within +-1pp (of 6)", int((S4.p_TOST_1pp < .05).sum()), 0, 0)

# ---------------- 3. S2: colour (corrected window) ----------------
sect("3. Colour (S2)")
cnt = D5.col.value_counts().rename("n_2007_2018"); print(cnt.to_string()); cnt.to_csv(OUT / "S2_colour_counts.csv")
S = D5[D5.col != "unknown"].copy()
for nm, key in (("gold", "gold"), ("green", "green"), ("hyb", "hybrid"), ("bro", "bronze")): S[nm] = (S.col == key).astype(int)
rows = []
for tag, form, fe in (SPECS[0], SPECS[1], SPECS[4]):
    m = pf.feols(f"c5 ~ gold + green + hyb + bro {form} | {fe}", data=S, vcov={"CRV1": "jr"})
    b = m.coef(); V = np.asarray(m._vcov); nms = list(b.index); i, j = nms.index("green"), nms.index("gold")
    for k in ("gold", "green", "hyb", "bro"):
        c, se = float(b[k]) * 100, float(m.se()[k]) * 100; rows.append((tag, k, c, se, c - 1.96 * se, c + 1.96 * se, int(m._N)))
    d = (b.iloc[i] - b.iloc[j]) * 100; se = np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]) * 100
    rows.append((tag, "green-gold", d, se, d - 1.96 * se, d + 1.96 * se, int(m._N)))
S3 = pd.DataFrame(rows, columns=["spec", "term", "pp", "se", "lo", "hi", "n"]); print(S3.round(2).to_string(index=False)); S3.to_csv(OUT / "S3_colour.csv", index=False)

# ---------------- 4. S3: interaction (corrected window) ----------------
sect("4. OA x late-period interaction (S3)")
s = D5.copy(); s["oa_late"] = s.oa * (s.year >= 2013).astype(int); rows = []
for tag, form, fe in (SPECS[0], SPECS[1], SPECS[3], SPECS[4]):
    m = pf.feols(f"c5 ~ oa + oa_late {form} | {fe}", data=s, vcov={"CRV1": "jr"}); c, se = float(m.coef()["oa_late"]) * 100, float(m.se()["oa_late"]) * 100
    rows.append((tag, c, se, c - 1.96 * se, c + 1.96 * se, 2 * (1 - stats.norm.cdf(abs(c / se))), int(m._N)))
INT = pd.DataFrame(rows, columns=["spec", "pp", "se", "lo", "hi", "p", "n"]); print(INT.round(3).to_string(index=False)); INT.to_csv(OUT / "S3_interaction.csv", index=False)
chk("interaction min (pp)", INT.pp.min(), -2.5, 0.1); chk("interaction max (pp)", INT.pp.max(), 2.3, 0.1)

# ---------------- 5. S4: zero-truncated Poisson ----------------
sect("5. ZTP cross-check (S4)")
try:
    import patsy
    from statsmodels.discrete.truncated_model import TruncatedLFPoisson
    rng = np.random.default_rng(SEED + 1)
    s = PC.copy(); s["yr"] = s.year.astype(str); X = patsy.dmatrix("oa + lac + lref + C(yr)", s, return_type="dataframe"); y = s.n5.values; Xv = X.values
    full = TruncatedLFPoisson(y, Xv, truncation=0).fit(disp=0, maxiter=300); c0, se0 = full.params[1], full.bse[1]
    idx = [np.array(v) for v in pd.Series(np.arange(len(s))).groupby(s.jr.values).apply(list).values]; bs = []
    for _ in range(B_ZTP):
        pick = rng.integers(0, len(idx), len(idx)); ii = np.concatenate([idx[p] for p in pick])
        try:
            r = TruncatedLFPoisson(y[ii], Xv[ii], truncation=0).fit(start_params=full.params, disp=0, maxiter=200)
            if np.isfinite(r.params[1]): bs.append(r.params[1])
        except Exception: pass
    bs = np.array(bs); seb = bs.std(ddof=1); lp, hp = np.percentile(bs, [2.5, 97.5])
    print(f"RR {np.exp(c0):.3f} | naive [{np.exp(c0-1.96*se0):.3f},{np.exp(c0+1.96*se0):.3f}] | boot-SE [{np.exp(c0-1.96*seb):.3f},{np.exp(c0+1.96*seb):.3f}] | percentile [{np.exp(lp):.3f},{np.exp(hp):.3f}] | ok {len(bs)}/{B_ZTP}")
    chk("ZTP RR", np.exp(c0), 1.02); chk("ZTP naive lo", np.exp(c0 - 1.96 * se0), 0.68); chk("ZTP naive hi", np.exp(c0 + 1.96 * se0), 1.54)
    if not QUICK: chk("ZTP boot-SE lo", np.exp(c0 - 1.96 * seb), 0.39, 0.15); chk("ZTP boot-SE hi", np.exp(c0 + 1.96 * seb), 2.68, 0.5)
    pd.DataFrame([dict(RR=np.exp(c0), lo_naive=np.exp(c0-1.96*se0), hi_naive=np.exp(c0+1.96*se0), lo_bootse=np.exp(c0-1.96*seb), hi_bootse=np.exp(c0+1.96*seb), lo_pct=np.exp(lp), hi_pct=np.exp(hp), n_ok=len(bs))]).to_csv(OUT / "S4_ztp.csv", index=False)
except Exception as e: print("[ZTP skipped]", str(e)[:150])

# ---------------- 6. S1: causal forest (exploratory) ----------------
if RUN_GRF:
    sect("6. Causal forest (S1)")
    try:
        from econml.dml import CausalForestDML
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        rng = np.random.default_rng(SEED + 2); ds = D5.iloc[rng.choice(len(D5), size=min(40000, len(D5)), replace=False)].copy()
        Xh = ds[["lac", "year", "lref"]].assign(tag=ds.tag.astype(int)).values; W = np.column_stack([ds.pt.astype("category").cat.codes.values])
        cf = CausalForestDML(model_y=HistGradientBoostingRegressor(max_iter=150, random_state=SEED), model_t=HistGradientBoostingClassifier(max_iter=150, random_state=SEED),
                             discrete_treatment=True, n_estimators=400, min_samples_leaf=40, cv=3, random_state=SEED)
        cf.fit(ds.c5.values, ds.oa.values, X=Xh, W=W); tau = cf.effect(Xh); lo, hi = cf.effect_interval(Xh, alpha=.05); ds["tau"] = tau
        ate = float(cf.ate(Xh)) * 100; ci = [float(v) * 100 for v in cf.ate_interval(Xh)]
        print(f"ATE {ate:.2f} pp, CI [{ci[0]:.2f},{ci[1]:.2f}] | share individually significant {((lo>0)|(hi<0)).mean():.3f}")
        chk("GRF ATE (pp; subsample-dependent)", ate, 1.28, 0.3)
        dec = ds.groupby("ac_dec").tau.agg(["mean", "size"]); dec["mean"] *= 100; print(dec.round(2).to_string()); dec.to_csv(OUT / "S1_grf_deciles.csv")
    except ImportError: print("[GRF skipped] pip install econml")

# ---------------- 7. additional checks ----------------
sect("7A. Joint bootstrap: total vs probability x intensity (year FE + controls, journal-cluster bootstrap)")
def three(s):
    mt = pf.fepois("n5 ~ oa + lac + lref | year", data=s, vcov="iid"); mp = pf.fepois("c5 ~ oa + lac + lref | year", data=s, vcov="iid")
    mi = pf.fepois("n5 ~ oa + lac + lref | year", data=s[s.n5 >= 1], vcov="iid")
    return np.array([float(m.coef()["oa"]) for m in (mt, mp, mi)])
pt = three(D5); chk("Table5 total RR", np.exp(pt[0]), 1.320); chk("Table5 prob RR", np.exp(pt[1]), 1.134); chk("Table5 intensity RR", np.exp(pt[2]), 1.125)
rng = np.random.default_rng(SEED + 3); groups = [np.array(v) for v in D5.groupby("jr").indices.values()]; bs = []
for _ in range(B_JOINT):
    pick = rng.integers(0, len(groups), len(groups)); bs.append(three(D5.iloc[np.concatenate([groups[p] for p in pick])]))
bs = np.array(bs); gap = bs[:, 0] - bs[:, 1] - bs[:, 2]
J = pd.DataFrame({"component": ["total", "probability", "intensity", "total/(prob x int)"],
                  "RR": [*np.exp(pt), np.exp(pt[0] - pt[1] - pt[2])],
                  "lo": [*np.exp(np.percentile(bs, 2.5, axis=0)), np.exp(np.percentile(gap, 2.5))],
                  "hi": [*np.exp(np.percentile(bs, 97.5, axis=0)), np.exp(np.percentile(gap, 97.5))]})
print(J.round(3).to_string(index=False)); J.to_csv(OUT / "A_joint_bootstrap.csv", index=False)
print("[note] A ratio interval that contains 1 supports reading Equation 3 as an adequate approximation.")

sect("7B. Equivalence on the ratio scale (2007-18)")
rows = []
for _, r in LAD.iterrows():
    for lab, c, se in (("population", r.pop_c, r.pop_se), ("patent-cited", r.pc_c, r.pc_se)):
        rows.append((r.spec, lab, np.exp(c), tost_log(c, se, 0.8, 1.25), tost_log(c, se, 2 / 3, 1.5)))
EQ = pd.DataFrame(rows, columns=["spec", "sample", "RR", "p_TOST_0.80-1.25", "p_TOST_0.67-1.50"]); print(EQ.round(3).to_string(index=False)); EQ.to_csv(OUT / "B_equiv_ratio.csv", index=False)

sect("7C. Missing source-title sensitivity")
Dd = D5[~D5.jr_missing]; Dp = D5.copy(); Dp.loc[Dp.jr_missing, "jr"] = "NA_POOLED"; rows = []
for lab, dd in (("base (own cluster)", D5), ("drop missing", Dd), ("pool missing", Dp)):
    r = [lab, len(dd)]
    for tag, form, fe, kind in (("year FE", "", "year", "lpm"), ("journal FE+AC,Ref", "+ lac + lref", "year + jr", "lpm"), ("journal FE+AC,Ref", "+ lac + lref", "year + jr", "pois")):
        m, c, se = fit(dd, "c5" if kind == "lpm" else "n5", form, fe, kind); r.append(c * 100 if kind == "lpm" else np.exp(c))
    rows.append(r)
MS = pd.DataFrame(rows, columns=["variant", "n", "LPM year FE (pp)", "LPM journal FE (pp)", "Poisson journal FE (RR)"]); print(MS.round(3).to_string(index=False)); MS.to_csv(OUT / "C_missing_journal.csv", index=False)
print("missing vs non-missing: OA share %.3f / %.3f ; 5y cite rate %.4f / %.4f" % (D5[D5.jr_missing].oa.mean(), Dd.oa.mean(), D5[D5.jr_missing].c5.mean(), Dd.c5.mean()))

sect("7D. Leave-top-journals-out (ranked by number of patent-cited papers)")
top = PC.groupby("jr").size().sort_values(ascending=False); print("top 5 journals:", list(top.index[:5])); rows = []
for k in (0, 1, 3, 5, 10):
    dd = D5[~D5.jr.isin(top.index[:k])]
    m1, c1, _ = fit(dd, "c5", "+ lac + lref", "year + jr", "lpm"); m2, c2, _ = fit(dd, "n5", "+ lac + lref", "year", "pois")
    rows.append((k, len(dd), c1 * 100, np.exp(c2)))
LO = pd.DataFrame(rows, columns=["dropped_top_k", "n", "LPM journal FE (pp)", "Poisson year FE+AC,Ref (RR)"]); print(LO.round(3).to_string(index=False)); LO.to_csv(OUT / "D_leave_out.csv", index=False)

sect("7E. Exact matching + within-cell permutation inference (journal x year x AC decile)")
M = D5[["jr", "year", "ac_dec", "oa", "c5"]].copy(); M["cell"] = pd.factorize(M.jr + "|" + M.year.astype(str) + "|" + M.ac_dec.astype(str))[0]
n1 = M.groupby("cell").oa.transform("sum"); n0 = M.groupby("cell").oa.transform("size") - n1
M = M[(n1 > 0) & (n0 > 0)].sort_values("cell").reset_index(drop=True); M["cell"] = pd.factorize(M.cell)[0]
cell = M.cell.values; oa = M.oa.values.astype(float); y = M.c5.values.astype(float); K = cell.max() + 1
N1 = np.bincount(cell, weights=oa); N0 = np.bincount(cell) - N1; w = N1 * N0 / (N1 + N0)
def stat(v): return (w * (np.bincount(cell, weights=v * oa, minlength=K) / N1 - np.bincount(cell, weights=v * (1 - oa), minlength=K) / N0)).sum() / w.sum()
obs = stat(y); d_obs = np.bincount(cell, weights=y * oa, minlength=K) / N1 - np.bincount(cell, weights=y * (1 - oa), minlength=K) / N0
jc = pd.factorize(M.groupby("cell").jr.first().values)[0]; num_j = np.bincount(jc, weights=w * d_obs); den_j = np.bincount(jc, weights=w); rng = np.random.default_rng(SEED + 4)
bm = [num_j[p].sum() / den_j[p].sum() for p in (rng.integers(0, len(num_j), len(num_j)) for _ in range(B_MATCH))]
perm = np.array([stat(y[np.lexsort((rng.random(len(y)), cell))]) for _ in range(B_PERM)]); p_ri = (1 + (np.abs(perm) >= abs(obs)).sum()) / (1 + B_PERM)
print(f"matching {obs*100:.2f} pp, bootstrap CI [{np.percentile(bm,2.5)*100:.2f},{np.percentile(bm,97.5)*100:.2f}], cells {K:,}, journals {len(num_j):,}, permutation p = {p_ri:.3f}")
chk("matching estimate (pp)", obs * 100, 0.14, 0.05)
pd.DataFrame([dict(est_pp=obs * 100, lo=np.percentile(bm, 2.5) * 100, hi=np.percentile(bm, 97.5) * 100, cells=K, journals=len(num_j), p_perm=p_ri)]).to_csv(OUT / "E_match_perm.csv", index=False)

sect("7H. Journal-FE LPM by within-year AC tercile (exploratory counterpart of S1b)")
D5["ac_ter"] = pd.cut(D5.ac_pct, [0, 1 / 3, 2 / 3, 1], labels=False, include_lowest=True); rows = []
for t in range(3):
    dd = D5[D5.ac_ter == t]; m, c, se = fit(dd, "c5", "+ lac + lref", "year + jr", "lpm"); rows.append((t, len(dd), dd[dd.oa == 0].c5.mean() * 100, c * 100, (c - 1.96 * se) * 100, (c + 1.96 * se) * 100))
HT = pd.DataFrame(rows, columns=["AC tercile", "n", "closed rate %", "pp", "lo", "hi"]); print(HT.round(2).to_string(index=False)); HT.to_csv(OUT / "H_terciles.csv", index=False)

# ---------------- 8. DML (read v15) and specification curve ----------------
sect("8. DML check (v15 files) and specification curve")
try:
    d1 = pd.read_csv(V15 / "dml.csv"); d2 = pd.read_csv(V15 / "dml_ext.csv")
    for df_, exps in ((d1, (1.63, 0.77)), (d2, (1.33, 0.64))):
        z = df_[df_.period == "2007-18"].reset_index(drop=True)
        for i_ in range(2): chk(f"DML {z.spec[i_]}", z.theta[i_] * 100, exps[i_])
except Exception as e: print("[DML files not read]", str(e)[:100])
if RUN_SPEC:
    LASTY = {"c5": 2018, "c3": 2020}
    SUBS = {"all": lambda d: d, "tagged": lambda d: d[d.tag], "non-tagged": lambda d: d[~d.tag], "gold/hybrid": lambda d: d[d.col.isin(["gold", "hybrid", "closed"])]}
    out = []
    for o in ("c5", "c3"):
        for pn, (a, b) in {"early": (2007, 2012), "late": (2013, 2018), "pooled": (2007, 2018)}.items():
            for sn, f in SUBS.items():
                ss = f(D[D.year.between(a, min(b, LASTY[o]))])
                for tag, form, fe in SPECS:
                    try:
                        m, c, se = fit(ss, o, form, fe, "lpm"); out.append((o, pn, sn, tag, c * 100, c - 1.96 * se > 0, c + 1.96 * se < 0))
                    except Exception: pass
    SC = pd.DataFrame(out, columns=["outcome", "period", "sample", "spec", "pp", "sig_pos", "sig_neg"]); SC.to_csv(OUT / "spec_curve_v16.csv", index=False)
    print(SC.groupby("spec").agg(n=("pp", "size"), median_pp=("pp", "median"), share_sig_pos=("sig_pos", "mean"), share_sig_neg=("sig_neg", "mean")).round(3).to_string())
    chk("spec n", len(SC), 120, 0); chk("spec median pp", SC.pp.median(), 1.03, 0.02); chk("spec p05", SC.pp.quantile(.05), -0.18, 0.03); chk("spec p95", SC.pp.quantile(.95), 3.80, 0.05)
    chk("# sig negative", int(SC.sig_neg.sum()), 0, 0)

# ---------------- 9. report ----------------
sect("MANUSCRIPT VERIFICATION REPORT")
R = pd.DataFrame(REPORT, columns=["item", "recomputed", "manuscript", "status"]); print(R.to_string(index=False)); R.to_csv(OUT / "verification_report.csv", index=False)
print(f"\nPASS {int((R.status=='PASS').sum())} / {len(R)}  | CHECK items need manual reconciliation (see verification_report.csv)")
print("outputs ->", OUT)
