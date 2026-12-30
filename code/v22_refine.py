import os, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
base = Path(os.environ["BASE"])
src = (base / "v20_mlr.py").read_text()
exec(src[:src.index("# ---------------- M1.")])
OUT = base / "outputs_R1_v22"

LEX = (r"\btraffic\b|\brailways?\b|\brail\b|high[- ]speed (?:train|rail)|(?<!delivery )\bvehicles?\b|\bvehicular\b|\bhighways?\b|"
       r"\bpavements?\b|\basphalt\b|\broads? (?:network|safety|traffic|transport|user|surface)|\bfreight\b|public transit|urban transit|"
       r"\bsubway\b|\bmetro (?:line|station|system)|\bairports?\b|\baviation\b|\bmaritime\b|\bshipping\b|\bships?\b|\blogistics\b|"
       r"\bdrivers?\b|autonomous driving|driving (?:behavio|safety|cycle)|intelligent transport|transportation|"
       r"travel (?:time|demand|behavio)|\bparking\b|\bpedestrians?\b|\bbicycl")
fos = D5["Fields of Study"].fillna("").astype(str).str.lower()
title = D5["Title"].fillna("").astype(str).str.lower()
text = title + " " + D5["Abstract"].fillna("").astype(str).str.lower()
materials = fos.apply(lambda s: "materials science" in [t.strip() for t in s.split(";")])

lab = pd.read_csv(base / "outputs_R1_v21/C_scope_sample.csv")
lab["in_scope"] = pd.to_numeric(lab["in_scope"], errors="coerce")
lab = lab.dropna(subset=["in_scope"]).drop_duplicates("Lens ID")
pos = pd.Series(D5.index, index=D5["Lens ID"].astype(str))
lab["i"] = lab["Lens ID"].astype(str).map(pos); lab = lab.dropna(subset=["i"]); idx = lab.i.astype(int).to_numpy()
y = lab.in_scope.astype(int).to_numpy()
g = materials.to_numpy()[idx]
w = np.where(g, materials.sum() / g.sum(), (~materials).sum() / (~g).sum())     # back to corpus proportions
print(f"labelled {len(y)} | weighted in-scope share of corpus {np.average(y, weights=w):.3f}")

# candidate definitions (none of them uses OA status or patent citations)
flags = {"title_lexicon": title.str.contains(LEX, regex=True).to_numpy(),
         "title_abstract_lexicon": text.str.contains(LEX, regex=True).to_numpy()}
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=30000, stop_words="english", sublinear_tf=True)
X = vec.fit_transform(text); Xl = X[idx]
def model(): return LogisticRegression(C=4, class_weight="balanced", max_iter=2000)
oof = np.zeros(len(y), bool)
for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(Xl, y):
    oof[te] = model().fit(Xl[tr], y[tr]).predict(Xl[te]).astype(bool)
flags["classifier"] = model().fit(Xl, y).predict(X).astype(bool)

rows = []
for name, f in flags.items():
    p = oof if name == "classifier" else f[idx]            # classifier is scored out of fold
    tp = w[p & (y == 1)].sum(); prec = tp / max(w[p].sum(), 1e-9); rec = tp / w[y == 1].sum()
    rows.append((name, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9), int(p.sum()), int(f.sum())))
V = pd.DataFrame(rows, columns=["definition", "precision", "recall", "F1", "labelled_selected", "corpus_selected"])
save(V, "A_validation.csv", "A. Scope definitions against hand labels (weighted)")
# rule fixed in advance: precision >= 0.85, then highest recall; otherwise highest precision
ok = V[V.precision >= 0.85]
best = (ok.sort_values("recall").iloc[-1] if len(ok) else V.sort_values("precision").iloc[-1]).definition
print("PRIMARY definition:", best, "" if len(ok) else "(no definition reaches precision 0.85)")

ALL = []
for name, f in flags.items():
    d = D5[f]
    print(f"\n{name}: papers {len(d):,}, cited {int(d.c5.sum()):,}")
    p = ladder(d, "oa"); p.insert(0, "definition", name); p["primary"] = name == best; ALL.append(p)
save(pd.concat(ALL).drop(columns="label"), "B_ladder_by_scope.csv", "B. Ladder by scope definition")

# fresh hold-out sample for the primary definition (label in_scope again)
rest = D5.drop(index=idx); f = pd.Series(flags[best], index=D5.index).loc[rest.index]
h = pd.concat([rest[f].sample(min(150, int(f.sum())), random_state=SEED + 1).assign(selected=1),
               rest[~f].sample(min(150, int((~f).sum())), random_state=SEED + 2).assign(selected=0)])
h = h.sample(frac=1, random_state=SEED)[["Lens ID", "Title", "Abstract", "selected"]]
h.drop(columns="selected").assign(in_scope="").to_csv(OUT / "C_holdout_to_label.csv", index=False, encoding="utf-8-sig")
h[["Lens ID", "selected"]].to_csv(OUT / "C_holdout_key.csv", index=False)
pd.DataFrame({"Lens ID": D5["Lens ID"], **{k: v.astype(int) for k, v in flags.items()}}).to_csv(OUT / "D_scope_flags.csv", index=False)
print("\nDONE ->", OUT)
