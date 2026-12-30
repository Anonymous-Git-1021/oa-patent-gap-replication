import os
from pathlib import Path
base = Path(os.environ["BASE"])
src = (base / "v20_mlr.py").read_text()
exec(src[:src.index("# ---------------- M1.")])
OUT = base / "outputs_R1_v25"
flags = pd.read_csv(base / "outputs_R1_v22/D_scope_flags.csv").astype({"Lens ID": str}).set_index("Lens ID")
ids = D5["Lens ID"].astype(str)
corpus = lambda name: D5[ids.map(flags[name]).to_numpy() == 1]

def within(a, codes):
    a = a.copy(); cnt = [np.bincount(k) for k in codes]
    for _ in range(100000):
        delta = 0.0
        for k, n in zip(codes, cnt):
            m = np.bincount(k, weights=a) / n; a -= m[k]; delta = max(delta, np.abs(m).max())
        if delta < 1e-8: return a
    raise RuntimeError("demeaning did not converge")

def jfe(d, y="c5", x="oa"):
    S = d[d.groupby("jr").jr.transform("size") > 1]
    codes = [pd.factorize(S.year)[0], pd.factorize(S.jr)[0]]
    W = np.column_stack([within(S[c].to_numpy(float), codes) for c in (y, x, "lac", "lref")])
    X, yy = W[:, 1:], W[:, 0]; inv = np.linalg.inv(X.T @ X); b = inv @ X.T @ yy; u = yy - X @ b
    G = codes[1].max() + 1; sc = np.column_stack([np.bincount(codes[1], weights=X[:, j] * u) for j in range(3)])
    N, K = len(yy), 3 + codes[0].max() + 1
    V = inv @ (sc.T @ sc) @ inv * G / (G - 1) * (N - 1) / (N - K); se = np.sqrt(V[0, 0])
    return b[0] * 100, (b[0] - 1.96 * se) * 100, (b[0] + 1.96 * se) * 100, (abs(b[0]) + 1.645 * se) * 100, N

def gelbach(yr, jr, y, oa, lac, lref):
    W = [within(v, [yr, jr]) for v in (y, oa, lac, lref)]
    X = np.column_stack(W[1:]); b = np.linalg.lstsq(X, W[0], rcond=None)[0]
    fe = y - (W[0] - X @ b) - np.column_stack([oa, lac, lref]) @ b
    ox = within(oa, [yr]); slope = lambda v: ox @ within(v, [yr]) / (ox @ ox)
    return np.array([slope(y), b[0], b[1] * slope(lac), b[2] * slope(lref), slope(fe)]) * 100

cols = ["pp", "lo", "hi", "min_margin_pp", "N"]
r = jfe(D5); print(f"check: {r[0]:.3f} pp, N {r[4]:,} (expected 0.649, 75,176)")
if abs(r[0] - 0.649) > 0.005 or r[4] != 75176: raise SystemExit("reproduction check FAILED")

save(pd.DataFrame([("keyword", *r)] + [(n, *jfe(corpus(n))) for n in ("title_lexicon", "title_abstract_lexicon")],
                  columns=["definition"] + cols), "A_jfe_by_scope.csv", "A. Journal FE by scope")
C = corpus("title_lexicon").copy(); print(f"\nprimary corpus: papers {len(C):,}, cited {int(C.c5.sum()):,}")

rows = []
for k in (1, 2, 3, 5):
    C["yk"] = (C.n5 >= k).astype(int)
    for tag, form, fe in SPECS[:2]:
        c, se, N = fit(C, "yk", "oa", form, fe)
        rows.append((k, tag, c * 100, (c - 1.96 * se) * 100, (c + 1.96 * se) * 100, (abs(c) + 1.645 * se) * 100, N, int(C.yk.sum())))
    rows.append((k, "journal FE + AC, Ref", *jfe(C, "yk"), int(C.yk.sum())))
save(pd.DataFrame(rows, columns=["families_at_least", "spec"] + cols + ["events"]), "B_thresholds.csv", "B. Thresholds")

S = C[C.groupby("jr").jr.transform("size") > 1].reset_index(drop=True)
code = lambda v: pd.factorize(v)[0]
arr = [S[c].to_numpy(float) for c in ("c5", "oa", "lac", "lref")]; yr, jr = code(S.year), code(S.jr)
pt = gelbach(yr, jr, *arr)
rng = np.random.default_rng(SEED); idx = [np.asarray(v) for v in S.groupby("jr").indices.values()]; bs = []
for i in range(B):
    pick = rng.integers(0, len(idx), len(idx)); ii = np.concatenate([idx[p] for p in pick])
    lab = np.repeat(np.arange(len(pick)), [len(idx[p]) for p in pick])
    bs.append(gelbach(code(yr[ii]), lab, *[a[ii] for a in arr]))
    if (i + 1) % 50 == 0: print("bootstrap", i + 1)
save(pd.DataFrame({"quantity": ["year-FE gap", "conditioned gap", "academic citations", "references", "journal"],
                   "pp": pt, "lo": np.percentile(bs, 2.5, axis=0), "hi": np.percentile(bs, 97.5, axis=0)}),
     "C_gelbach.csv", f"C. Gelbach (N={len(S):,})")

save(ladder(C, "funded"), "D_funded.csv", "D. Funding-recorded label")
save(pd.DataFrame([jfe(C, "c5", "funded")], columns=cols), "E_funded_jfe.csv", "E. Funding-recorded, journal FE")
print("\nDONE ->", OUT)
