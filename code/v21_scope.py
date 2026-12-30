import os
from pathlib import Path
base = Path(os.environ["BASE"])
src = (base / "v20_mlr.py").read_text()
exec(src[:src.index("# ---------------- M1.")])          # same data and functions as v20
OUT = base / "outputs_R1_v21"
fos = D5["Fields of Study"].fillna("").astype(str).str.lower()
mat = fos.apply(lambda s: "materials science" in [t.strip() for t in s.split(";")])

# A. with and without the materials-science tag
for name, d in (("without_materials", D5[~mat]), ("materials_only", D5[mat])):
    print(f"\n{name}: papers {len(d):,}, cited {int(d.c5.sum()):,}")
    save(ladder(d, "oa"), f"A_{name}.csv", name)

# B. journal-FE gap as cohorts are added (5-year window)
rows = []
for a, b in ((2007, 2012), (2007, 2015), (2007, 2016), (2007, 2017), (2007, 2018), (2013, 2015), (2016, 2018)):
    for tag, form, fe in (SPECS[1], SPECS[4]):
        c, se, N = fit(D5[D5.year.between(a, b)], "c5", "oa", form, fe)
        rows.append((f"{a}-{b}", tag, c * 100, (c - 1.96 * se) * 100, (c + 1.96 * se) * 100, N))
save(pd.DataFrame(rows, columns=["cohorts", "spec", "pp", "lo", "hi", "N"]), "B_cohorts.csv", "B. Cohort composition")

# C. random titles for a manual scope check (in_scope: fill in 1 or 0)
rows = []
for name, d in (("materials", D5[mat]), ("other", D5[~mat])):
    s = d.sample(min(100, len(d)), random_state=SEED)
    cols = [c for c in ("Lens ID", "year", "Title", "Source Title", "Fields of Study") if c in s.columns]
    rows.append(s[cols].assign(group=name, in_scope=""))
pd.concat(rows).to_csv(OUT / "C_scope_sample.csv", index=False, encoding="utf-8-sig")
print("\nDONE ->", OUT)
