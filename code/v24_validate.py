import os, sys
from pathlib import Path
import numpy as np, pandas as pd
base = Path(os.environ["BASE"]); step = sys.argv[1]; sys.argv = sys.argv[:1]
src = (base / "v20_mlr.py").read_text()
exec(src[:src.index("# ---------------- M1.")])
OUT = base / "outputs_R1_v24"
def read(p): d = pd.read_csv(p); d["Lens ID"] = d["Lens ID"].astype(str); return d
ids = D5["Lens ID"].astype(str)
flag = ids.map(read(base / "outputs_R1_v22/D_scope_flags.csv").set_index("Lens ID").title_lexicon).to_numpy() == 1

if step == "sample":
    if (OUT / "V_coder1.csv").exists(): raise SystemExit("V_coder1.csv already exists: not overwritten")
    used = set()
    for f in ("outputs_R1_v21/C_scope_sample.csv", "outputs_R1_v22/C_holdout_to_label.csv", "outputs_R1_v24/pilot_A.csv"):
        used |= set(read(base / f)["Lens ID"])
    free = ~ids.isin(used).to_numpy()
    s = pd.concat([D5[flag & free].sample(min(200, int((flag & free).sum())), random_state=SEED + 10).assign(selected=1),
                   D5[~flag & free].sample(min(150, int((~flag & free).sum())), random_state=SEED + 11).assign(selected=0)])
    s = s.sample(frac=1, random_state=SEED)
    blank = s[["Lens ID", "Title", "Abstract"]].assign(in_scope="")
    blank.to_csv(OUT / "V_coder1.csv", index=False, encoding="utf-8-sig")
    blank.sample(min(100, len(blank)), random_state=SEED + 12).to_csv(OUT / "V_coder2.csv", index=False, encoding="utf-8-sig")
    s[["Lens ID", "selected"]].to_csv(OUT / "V_key.csv", index=False)
    print("label V_coder1.csv (all) and V_coder2.csv (100, independently)")

elif step == "score":
    a, b = read(OUT / "V_coder1.csv"), read(OUT / "V_coder2.csv")
    for n, d in (("V_coder1", a), ("V_coder2", b)):
        d["in_scope"] = pd.to_numeric(d.in_scope, errors="coerce")
        bad = int((~d.in_scope.isin([0, 1])).sum())
        if bad: raise SystemExit(f"{n}: {bad} records not labelled 1/0")
    m = a[["Lens ID", "in_scope"]].merge(b[["Lens ID", "in_scope"]], on="Lens ID", suffixes=("1", "2"))
    x, y = m.in_scope1, m.in_scope2; po = (x == y).mean(); pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    kappa = (po - pe) / (1 - pe)
    d = a.merge(read(OUT / "V_key.csv"), on="Lens ID"); g = d.groupby("selected").in_scope.mean(); n1 = int((d.selected == 1).sum())
    p, z = g[1], 1.96; c = (p + z*z/(2*n1)) / (1 + z*z/n1); h = z * np.sqrt(p*(1-p)/n1 + z*z/(4*n1*n1)) / (1 + z*z/n1)
    rec = p * flag.sum() / (p * flag.sum() + g[0] * (~flag).sum())
    print(f"kappa {kappa:.3f} | agreement {po:.3f} (n={len(m)})")
    print(f"precision {p:.3f} (95% CI {c-h:.3f}-{c+h:.3f}) | excluded in scope {g[0]:.3f} | recall {rec:.3f}")
    if kappa < 0.7 or p < 0.85: raise SystemExit("criteria not met (kappa >= 0.7 and precision >= 0.85): corpus not adopted")
    C = D5[flag]; print(f"corpus: papers {len(C):,}, cited {int(C.c5.sum()):,}")
    save(ladder(C, "oa"), "V_ladder.csv", "Ladder, title-lexicon corpus")

    # journal-FE LPM by alternating projections (used because the library solver did not converge)
    S = C[C.groupby("jr").jr.transform("size") > 1]
    codes = [pd.factorize(S.year)[0], pd.factorize(S.jr)[0]]; cnt = [np.bincount(k) for k in codes]
    W = S[["c5", "oa", "lac", "lref"]].to_numpy(float)
    for it in range(100000):
        delta = 0.0
        for k, n in zip(codes, cnt):
            for j in range(W.shape[1]):
                mu = np.bincount(k, weights=W[:, j]) / n; W[:, j] -= mu[k]; delta = max(delta, np.abs(mu).max())
        if delta < 1e-8: break
    X, yy = W[:, 1:], W[:, 0]; inv = np.linalg.inv(X.T @ X); beta = inv @ X.T @ yy; u = yy - X @ beta
    G = codes[1].max() + 1; sc = np.column_stack([np.bincount(codes[1], weights=X[:, j] * u) for j in range(X.shape[1])])
    N, K = len(yy), X.shape[1] + len(cnt[0])
    V = inv @ (sc.T @ sc) @ inv * G / (G - 1) * (N - 1) / (N - K); se = np.sqrt(V[0, 0])
    print(f"\njournal FE + AC, Ref (LPM): {beta[0]*100:.3f} pp [{(beta[0]-1.96*se)*100:.3f}, {(beta[0]+1.96*se)*100:.3f}] | N {N:,} | converged at iteration {it + 1}, last change {delta:.1e}")
