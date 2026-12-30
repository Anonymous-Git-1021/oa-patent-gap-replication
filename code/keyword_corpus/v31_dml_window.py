# DML and window-definition sensitivity, keyword corpus
from pathlib import Path
src = Path(__file__).with_name("v16_verify.py").read_text()
exec(src[:src.index("# ---------------- 1. ladder")])
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

f = Fm[(Fm.pri <= 2023) & ((Fm.pri - Fm.py) <= 5)]
D5["c5_old"] = (D5["Lens ID"].astype(str).map(f.groupby("paper_id").size()).fillna(0) >= 1).astype(int)
old = [fit(D5, "c5_old", form, fe, "lpm")[1] * 100 for _, form, fe in SPECS]
print("window without lower bound:", [round(v, 2) for v in old])

top = D5.jr.value_counts().head(250).index
jc = D5.jr.where(D5.jr.isin(top), "OTHER").astype("category").cat.codes.values
cv = CountVectorizer(tokenizer=lambda s: [t.strip() for t in s.split(";") if t.strip()], lowercase=True, binary=True, max_features=150, token_pattern=None)
fos = cv.fit_transform(D5["Fields of Study"].fillna("").astype(str).str.lower()).toarray().astype(np.float32)
base = np.column_stack([D5.year, D5.pt.astype("category").cat.codes, D5.lref, D5.tag.astype(int), jc]).astype(np.float32)
txt = TfidfVectorizer(max_features=20000, stop_words="english", min_df=5).fit_transform(D5.Abstract.fillna("").astype(str))
X0 = np.hstack([base, fos, TruncatedSVD(50, random_state=SEED).fit_transform(txt).astype(np.float32)])
sel = np.column_stack([D5.Funding.notna().astype(int), np.log1p(D5["Author/s"].fillna("").astype(str).str.count(";") + 1)]).astype(np.float32)
ac = D5[["lac"]].values.astype(np.float32)

def dml(X, y, t):
    ry, rt = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        for target, res in ((y, ry), (t, rt)):
            m = HGB(max_iter=250, learning_rate=.06, categorical_features=[1, 4], random_state=SEED).fit(X[tr], target[tr])
            res[te] = target[te] - m.predict_proba(X[te])[:, 1]
    th = (rt * ry).sum() / (rt ** 2).sum()
    g = pd.Series((ry - th * rt) * rt).groupby(D5.jr.values).sum()
    return th, np.sqrt((g ** 2).sum()) / (rt ** 2).sum()

specs = [("no AC", X0), ("+ AC", np.hstack([X0, ac])),
         ("+ funding, authors", np.hstack([X0, sel])), ("+ funding, authors, AC", np.hstack([X0, sel, ac]))]
rows = []
for name, X in specs:
    th, se = dml(X, D5.c5.values, D5.oa.values)
    rows.append((name, th * 100, (th - 1.96 * se) * 100, (th + 1.96 * se) * 100))
R = pd.DataFrame(rows, columns=["spec", "pp", "lo", "hi"])
print(R.round(2).to_string(index=False))
R.to_csv("keyword_dml.csv", index=False)
assert max(abs(a - b) for a, b in zip(old, [3.48, .16, .74, 1.17, .69])) <= 0.01
