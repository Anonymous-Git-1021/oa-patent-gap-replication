import os, math
from pathlib import Path
src = (Path(os.environ["BASE"]) / "v26_release.py").read_text()
exec(src[:src.index("J = jr.max() + 1")])
OUT = base / "outputs_R1_v27"; NB = 1000
T = CORP["title_lexicon"]; y1 = D5.c5.to_numpy() == 1
J = jr.max() + 1; one = np.ones(J)
chk = gap(T, one, "Year FE"); print(f"check: {chk:.3f} (expected 2.071)")
if abs(chk - 2.071) > 0.005: raise SystemExit("reproduction check FAILED")
tags = D5["Fields of Study"].fillna("").astype(str).str.lower().apply(lambda s: {t.strip() for t in s.split(";") if t.strip()})
freq = pd.Series([t for s in tags[T] for t in s]).value_counts()
F = {}
for f in freq.index:
    m = tags.apply(lambda s: f in s).to_numpy()
    if (T & m & y1).sum() >= 100 and (T & ~m & y1).sum() >= 100: F[f] = m
    if len(F) == 6: break
print("fields tested:", list(F))
specs = ["Year FE", "+ Citations, references", "Journal FE + citations, references"]
keys = [(f, s) for f in F for s in specs]
two = lambda f, s, mult: (gap(T & F[f], mult, s), gap(T & ~F[f], mult, s))
point = {k: two(*k, one) for k in keys}
rng = np.random.default_rng(SEED); bs = {k: np.empty((NB, 2)) for k in keys}
for b in range(NB):
    mult = np.bincount(rng.integers(0, J, J), minlength=J).astype(float)
    for k in keys: bs[k][b] = two(*k, mult)
    if (b + 1) % 100 == 0: print("bootstrap", b + 1, flush=True)
rows = []
for f, s in keys:
    a, c = point[f, s]; d = bs[f, s][:, 0] - bs[f, s][:, 1]; lo, hi = np.percentile(d, [2.5, 97.5])
    p = math.erfc(abs(a - c) / d.std(ddof=1) / math.sqrt(2))
    rows.append((f, s, int((T & F[f]).sum()), int((T & F[f] & y1).sum()), a, c, a - c, lo, hi, p))
R = pd.DataFrame(rows, columns=["field", "spec", "papers", "cited", "gap_in_field", "gap_outside", "diff_pp", "lo", "hi", "p"])
def holm(p):
    o = p.sort_values(); adj = np.minimum(np.maximum.accumulate(o.to_numpy() * np.arange(len(o), 0, -1)), 1)
    return pd.Series(adj, index=o.index)
R["p_holm"] = pd.concat([holm(g.p) for _, g in R.groupby("spec")])
save(R, "A_field_interactions.csv", "A. OA gap: in field minus outside field (title-rule corpus)")
print("\nDONE ->", OUT)
