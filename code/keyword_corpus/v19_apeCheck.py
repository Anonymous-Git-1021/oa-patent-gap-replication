# v19 | (1) Poisson average partial effect with journal-cluster bootstrap CI, (2) check of v18 CSVs
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, patsy, statsmodels.api as sm
warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv
BASE = Path("~/Research/TransDiff-CN_R1").expanduser()
OUT = BASE / "outputs_R1_v18"
src = (BASE / "v18_residual.py").read_text()
exec(compile(src[:src.index("# ---- A. strictly nested")], "v18_data_block", "exec"))  # loads D5 with identical definitions
B = 30 if QUICK else 200

print("\n======== C'. Poisson APE in probability units (year FE + AC, Ref) ========")
X = patsy.dmatrix("oa + lac + lref + C(year)", D5, return_type="dataframe"); cols = list(X.columns); io = cols.index("oa")
y = D5.c5.values.astype(float); oa = D5.oa.values == 1
X1, X0 = X.copy(), X.copy(); X1["oa"] = 1.0; X0["oa"] = 0.0; X1, X0 = X1.values, X0.values; Xv = X.values
def ape(idx):
    g = sm.GLM(y[idx], Xv[idx], family=sm.families.Poisson()).fit()
    p = g.params; d = np.exp(X1[idx] @ p) - np.exp(X0[idx] @ p); t = oa[idx]
    return np.array([np.exp(p[io]), d[t].mean() * 100, d.mean() * 100])
pt = ape(np.arange(len(D5)))
groups = [np.array(v) for v in D5.groupby("jr").indices.values()]; rng = np.random.default_rng(20261208 + 6); bs = []
for _ in range(B):
    pick = rng.integers(0, len(groups), len(groups))
    try: bs.append(ape(np.concatenate([groups[p] for p in pick])))
    except Exception: pass
bs = np.array(bs); lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
p0 = D5[D5.oa == 0].c5.mean()
Cdf = pd.DataFrame({"quantity": ["RR", "APE on OA papers (ATT), pp", "APE on all papers (ATE), pp"], "estimate": pt, "lo": lo, "hi": hi})
print(Cdf.round(3).to_string(index=False)); print(f"bootstrap ok {len(bs)}/{B} | Eq.4 (closed baseline {p0*100:.2f}%) {p0*(pt[0]-1)*100:.2f} pp | LPM year FE + AC, Ref: 0.13 pp (Table 4)")
Cdf.to_csv(OUT / "C_ape_ci.csv", index=False)

print("\n======== v18 CSV consistency check ========")
R = []
def chk(item, got, exp, tol=0.01): R.append((item, round(float(got), 4), exp, "PASS" if abs(got - exp) <= tol else "CHECK"))
a = pd.read_csv(OUT / "A_nested_ladder.csv")
for i, (e1, e2) in enumerate([(3.36, 2.30), (0.68, 1.44), (0.37, 1.29), (1.10, 1.45), (0.43, 1.22)]):
    chk(f"A {a.rung[i]} LPM", a.lpm_pp[i], e1); chk(f"A {a.rung[i]} pop RR", a.pop_RR[i], e2)
b = pd.read_csv(OUT / "B_common_sample_decomp.csv").set_index("component")
for k, e in {"total": (1.218, 1.024, 1.412), "probability": (1.030, 0.929, 1.131), "intensity": (1.124, 1.005, 1.270), "total/(prob x int)": (1.052, 0.977, 1.149)}.items():
    for j, c in enumerate(("RR", "lo", "hi")): chk(f"B {k} {c}", b.loc[k, c], e[j])
d = pd.read_csv(OUT / "D_overlap.csv"); chk("D overlap year FE", d.pp[0], 1.91); chk("D overlap year+journal FE", d.pp[1], 1.48)
bal = pd.read_csv(OUT / "D_balance.csv"); R.append(("D max |SMD| weighted < 0.03", round(float(bal.iloc[:, 2].abs().max()), 4), 0.03, "PASS" if bal.iloc[:, 2].abs().max() < 0.03 else "CHECK"))
e = pd.read_csv(OUT / "E_equiv_power.csv")
r = e[(e.spec == "journal FE + AC, Ref") & (e.margin_pp == 1.0) & (e.true_diff_pp == 0.0)].iloc[0]; chk("E power +-1pp, journal FE, true 0", r.power_now, 0.15); chk("E multiplier", r.sample_multiplier, 2.53)
r2 = e[(e.margin_pp == 2.0) & (e.true_diff_pp == 0.0)].power_now; chk("E power +-2pp min", r2.min(), 0.78); chk("E power +-2pp max", r2.max(), 0.96)
T = pd.DataFrame(R, columns=["item", "recomputed", "manuscript", "status"]); print(T.to_string(index=False))
print(f"\nPASS {(T.status=='PASS').sum()} / {len(T)}"); T.to_csv(OUT / "check_v19.csv", index=False)
