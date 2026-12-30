# v17 | final consistency check: manuscript numbers vs outputs_R1_v16 CSVs (no re-estimation)
from pathlib import Path
import pandas as pd, numpy as np

OUT = Path("~/Research/TransDiff-CN_R1/outputs_R1_v16").expanduser()
V15 = Path("~/Research/TransDiff-CN_R1/outputs_R1_v15").expanduser()
R = []
def rd(name, base=OUT):
    p = base / name
    if not p.exists():
        R.append((f"[missing file] {name}", np.nan, np.nan, "CHECK")); return None
    return pd.read_csv(p)
def chk(item, got, exp, tol=0.01):
    ok = (got is not None) and np.isfinite(got) and abs(got - exp) <= tol
    R.append((item, None if got is None else round(float(got), 4), exp, "PASS" if ok else "CHECK"))

# ---- ZTP (S4, Table 6, Section 4.4) ----
z = rd("S4_ztp.csv")
if z is not None:
    z = z.iloc[0]
    chk("ZTP RR", z.RR, 1.02); chk("ZTP naive lo", z.lo_naive, 0.68); chk("ZTP naive hi", z.hi_naive, 1.54)
    chk("ZTP boot-SE lo", z.lo_bootse, 0.42); chk("ZTP boot-SE hi", z.hi_bootse, 2.48)
    chk("ZTP percentile lo", z.lo_pct, 0.46); chk("ZTP percentile hi", z.hi_pct, 2.59)
    chk("ZTP bootstrap converged", z.n_ok, 200, 0)

# ---- Joint bootstrap, Equation 3 (Section 4.3) ----
j = rd("A_joint_bootstrap.csv")
if j is not None:
    j = j.set_index("component")
    chk("Eq3 ratio", j.loc["total/(prob x int)", "RR"], 1.035); chk("Eq3 ratio lo", j.loc["total/(prob x int)", "lo"], 1.009); chk("Eq3 ratio hi", j.loc["total/(prob x int)", "hi"], 1.077)
    chk("probability RR lo", j.loc["probability", "lo"], 0.98); chk("probability RR hi", j.loc["probability", "hi"], 1.37)
    chk("total RR lo", j.loc["total", "lo"], 1.12); chk("total RR hi", j.loc["total", "hi"], 1.62)

# ---- Causal forest (S1) ----
g = rd("S1_grf_deciles.csv")
if g is not None:
    m = g["mean"].values
    for i, e in enumerate([-0.12, 0.08, 0.14, 1.04, 1.01, 0.95, 2.41, 1.78, 2.09, 3.19]): chk(f"GRF decile {i} (pp)", m[i], e)
    R.append(("GRF deciles non-monotone (expected True)", int(not np.all(np.diff(m) >= 0)), 1, "PASS" if not np.all(np.diff(m) >= 0) else "CHECK"))

# ---- Matching + permutation (Table 6) ----
e = rd("E_match_perm.csv")
if e is not None:
    e = e.iloc[0]
    chk("matching est (pp)", e.est_pp, 0.14); chk("matching lo", e.lo, -1.73); chk("matching hi", e.hi, 2.04)
    chk("matching cells", e.cells, 1416, 0); chk("matching journals", e.journals, 461, 0); chk("permutation p", e.p_perm, 0.88, 0.02)

# ---- Missing journal and leave-out (Section 5) ----
c = rd("C_missing_journal.csv")
if c is not None:
    c = c.set_index("variant")
    chk("drop-missing LPM journal FE", c.loc["drop missing", "LPM journal FE (pp)"], 0.65); chk("pool-missing LPM journal FE", c.loc["pool missing", "LPM journal FE (pp)"], 0.26)
    chk("drop-missing Poisson RR", c.loc["drop missing", "Poisson journal FE (RR)"], 1.22)
d = rd("D_leave_out.csv")
if d is not None:
    chk("leave-out LPM min", d["LPM journal FE (pp)"].iloc[1:].min(), 0.66); chk("leave-out LPM max", d["LPM journal FE (pp)"].iloc[1:].max(), 0.91)
    chk("leave-out RR min", d["Poisson year FE+AC,Ref (RR)"].iloc[1:].min(), 1.28); chk("leave-out RR max", d["Poisson year FE+AC,Ref (RR)"].iloc[1:].max(), 1.42)

# ---- Ratio-scale equivalence (Section 5.2) ----
q = rd("B_equiv_ratio.csv")
if q is not None:
    q = q.set_index(["spec", "sample"])
    chk("TOST 0.80-1.25 patent-cited +AC,Ref", q.loc[("+ AC, Ref", "patent-cited"), "p_TOST_0.80-1.25"], 0.004, 0.002)
    chk("TOST 0.80-1.25 patent-cited AC bins", q.loc[("year x AC bins", "patent-cited"), "p_TOST_0.80-1.25"], 0.013, 0.002)
    chk("TOST 0.67-1.50 population journal FE", q.loc[("journal FE + AC, Ref", "population"), "p_TOST_0.67-1.50"], 0.009, 0.002)

# ---- Terciles (S1.4) ----
h = rd("H_terciles.csv")
if h is not None:
    for i, ex in enumerate([-0.44, -0.36, 0.40]): chk(f"AC tercile {i} (pp)", h.pp.iloc[i], ex)
    R.append(("All tercile CIs include zero (expected True)", int(((h.lo < 0) & (h.hi > 0)).all()), 1, "PASS" if ((h.lo < 0) & (h.hi > 0)).all() else "CHECK"))

# ---- Colour and interaction (S2, S3) ----
s3 = rd("S3_colour.csv")
if s3 is not None:
    s3 = s3.set_index(["spec", "term"])
    for sp, t, ex in [("year FE", "green-gold", 2.55), ("+ AC, Ref", "green-gold", -0.45), ("journal FE + AC, Ref", "green-gold", 1.37), ("+ AC, Ref", "bro", -1.45)]:
        chk(f"colour {t} | {sp}", s3.loc[(sp, t), "pp"], ex)
it = rd("S3_interaction.csv")
if it is not None:
    for i, ex in enumerate([-2.53, 1.98, 2.34, -0.40]): chk(f"interaction {it.spec.iloc[i]}", it.pp.iloc[i], ex)

# ---- Specification curve (Table 6, Figure 5) ----
sc = rd("spec_curve_v16.csv")
if sc is not None:
    chk("spec n", len(sc), 120, 0); chk("spec median", sc.pp.median(), 1.03, 0.02)
    chk("spec p05", sc.pp.quantile(.05), -0.18, 0.02); chk("spec p95", sc.pp.quantile(.95), 3.80, 0.02); chk("sig negative", int(sc.sig_neg.sum()), 0, 0)
    sh = sc.groupby("spec").sig_pos.mean()
    for k, ex in [("year FE", 0.917), ("bins + pub type", 0.333), ("year x AC bins", 0.125), ("+ AC, Ref", 0.0), ("journal FE + AC, Ref", 0.0)]: chk(f"share sig pos | {k}", sh[k], ex, 0.005)

# ---- DML (v15 files) ----
for fn, exps in (("dml.csv", (1.63, 0.77)), ("dml_ext.csv", (1.33, 0.64))):
    df = rd(fn, V15)
    if df is not None:
        z7 = df[df.period == "2007-18"].reset_index(drop=True)
        for i in range(2): chk(f"DML {z7.spec[i]}", z7.theta[i] * 100, exps[i])

# ---- verification_report from v16 must be all PASS ----
v = rd("verification_report.csv")
if v is not None: chk("v16 report: number of CHECK rows", int((v.status != "PASS").sum()), 0, 0)

T = pd.DataFrame(R, columns=["item", "recomputed", "manuscript", "status"])
print(T.to_string(index=False)); T.to_csv(OUT / "final_check_v17.csv", index=False)
n_ok = int((T.status == "PASS").sum())
print(f"\nPASS {n_ok} / {len(T)}")
print("CHECK 항목:", "없음 (최종 확정 가능)" if n_ok == len(T) else T[T.status != 'PASS'].item.tolist())
