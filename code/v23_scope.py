import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
base = Path(os.environ["BASE"]); step = sys.argv[1]; sys.argv = sys.argv[:1]
src = (base / "v20_mlr.py").read_text()
exec(src[:src.index("# ---------------- M1.")])
OUT = base / "outputs_R1_v23"; V21 = base / "outputs_R1_v21"; V22 = base / "outputs_R1_v22"
def read(p): d = pd.read_csv(p); d["Lens ID"] = d["Lens ID"].astype(str); return d
def write(d, name): d.to_csv(OUT / name, index=False, encoding="utf-8-sig")
def first_two_rounds():
    a = read(V21 / "C_scope_sample.csv")[["Lens ID", "in_scope"]]; b = read(V22 / "C_holdout_to_label.csv")[["Lens ID", "in_scope"]]
    d = pd.concat([a, b]); d["in_scope"] = pd.to_numeric(d.in_scope, errors="coerce")
    return d.dropna().drop_duplicates("Lens ID")
text_cols = D5.assign(**{"Lens ID": D5["Lens ID"].astype(str)})[["Lens ID", "Title", "Abstract"]]

if step == "reliab":
    s = first_two_rounds().sample(100, random_state=SEED)[["Lens ID"]].merge(text_cols, on="Lens ID")
    write(s.assign(in_scope2=""), "A_relabel_blind.csv"); print("label in_scope2 (1/0) in A_relabel_blind.csv")

elif step == "kappa":
    m = first_two_rounds().merge(read(OUT / "A_relabel_blind.csv"), on="Lens ID")
    m["in_scope2"] = pd.to_numeric(m.in_scope2, errors="coerce"); m = m.dropna(subset=["in_scope2"])
    a, b = m.in_scope.to_numpy(), m.in_scope2.to_numpy(); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    print(f"n {len(m)} | agreement {po:.3f} | kappa {(po - pe) / (1 - pe):.3f} | share in scope: first {a.mean():.3f}, second {b.mean():.3f}")
    write(m[a != b].assign(final=""), "B_adjudicate.csv"); print(f"{int((a != b).sum())} disagreements: fill 'final' in B_adjudicate.csv")

elif step == "train":
    lab = first_two_rounds().set_index("Lens ID")
    adj = OUT / "B_adjudicate.csv"
    if adj.exists():
        j = read(adj); j["final"] = pd.to_numeric(j.final, errors="coerce"); j = j.dropna(subset=["final"])
        lab.loc[j["Lens ID"], "in_scope"] = j.final.to_numpy(); print("adjudicated labels applied:", len(j))
    ids = D5["Lens ID"].astype(str); pos = pd.Series(D5.index, index=ids)
    lab = lab[lab.index.isin(pos.index)]; idx = pos.loc[lab.index].to_numpy(); y = lab.in_scope.astype(int).to_numpy()
    old = read(V22 / "D_scope_flags.csv").set_index("Lens ID").classifier.reindex(ids).to_numpy()
    mat = D5["Fields of Study"].fillna("").str.lower().apply(lambda s: "materials science" in [t.strip() for t in s.split(";")]).to_numpy()
    h = mat.astype(int) * 2 + old.astype(int)                       # 4 sampling strata
    w = (np.bincount(h, minlength=4) / np.maximum(np.bincount(h[idx], minlength=4), 1))[h[idx]]
    text = (D5["Title"].fillna("") + " " + D5["Abstract"].fillna("")).str.lower()
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=30000, stop_words="english", sublinear_tf=True).fit_transform(text)
    def model(): return LogisticRegression(C=4, class_weight="balanced", max_iter=2000)
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(X[idx], y):
        oof[te] = model().fit(X[idx][tr], y[tr]).predict_proba(X[idx][te])[:, 1]
    rows = []
    for t in np.arange(0.30, 0.81, 0.05):
        p = oof >= t; tp = w[p & (y == 1)].sum()
        rows.append((t, tp / max(w[p].sum(), 1e-9), tp / w[y == 1].sum()))
    V = pd.DataFrame(rows, columns=["threshold", "cv_precision", "cv_recall"]); save(V, "C_thresholds.csv", "Threshold choice (labels only)")
    ok = V[V.cv_precision >= 0.88]                                  # rule fixed in advance
    if not len(ok): raise SystemExit("no threshold reaches CV precision 0.88: label more records")
    t = float(ok.threshold.min()); flag = model().fit(X[idx], y).predict_proba(X)[:, 1] >= t
    print(f"labels {len(y)} | threshold {t:.2f} | corpus selected {int(flag.sum()):,} | weighted in-scope share {np.average(y, weights=w):.3f}")
    write(pd.DataFrame({"Lens ID": ids, "in_corpus": flag.astype(int)}), "D_flags.csv")
    free = ~ids.isin(lab.index); s1 = D5[flag & free]; s0 = D5[~flag & free]
    hold = pd.concat([s1.sample(min(200, len(s1)), random_state=SEED + 3).assign(selected=1),
                      s0.sample(min(150, len(s0)), random_state=SEED + 4).assign(selected=0)]).sample(frac=1, random_state=SEED)
    write(hold[["Lens ID", "Title", "Abstract"]].assign(in_scope=""), "E_holdout_to_label.csv")
    write(hold[["Lens ID", "selected"]], "E_holdout_key.csv"); print("label E_holdout_to_label.csv, then run: final")

elif step == "final":
    d = read(OUT / "E_holdout_to_label.csv").merge(read(OUT / "E_holdout_key.csv"), on="Lens ID")
    d["in_scope"] = pd.to_numeric(d.in_scope, errors="coerce")
    if d.in_scope.isna().any(): raise SystemExit(f"{int(d.in_scope.isna().sum())} records still unlabelled")
    m = d.groupby("selected").in_scope.mean(); n1 = int((d.selected == 1).sum()); p = m[1]; z = 1.96
    c = (p + z*z/(2*n1)) / (1 + z*z/n1); half = z * np.sqrt(p*(1-p)/n1 + z*z/(4*n1*n1)) / (1 + z*z/n1)
    flag = D5["Lens ID"].astype(str).map(read(OUT / "D_flags.csv").set_index("Lens ID").in_corpus).to_numpy() == 1
    N1, N0 = flag.sum(), (~flag).sum(); rec = p * N1 / (p * N1 + m[0] * N0)
    print(f"precision {p:.3f} (95% CI {c-half:.3f}-{c+half:.3f}) | excluded in scope {m[0]:.3f} | recall {rec:.3f}")
    if p < 0.85: raise SystemExit("precision below 0.85: not adopted as primary corpus")
    C = D5[flag]; print(f"corpus: papers {len(C):,}, cited {int(C.c5.sum()):,}")
    save(ladder(C, "oa"), "F_ladder_final.csv", "Ladder, validated corpus")
