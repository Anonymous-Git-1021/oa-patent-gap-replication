import os, shutil, hashlib, subprocess, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
base = Path(os.environ["BASE"])
src = (base / "v20_mlr.py").read_text()
exec(src[:src.index("# ---------------- M1.")])
OUT = base / "outputs_R1_v26"; NB = 500
flags = pd.read_csv(base / "outputs_R1_v22/D_scope_flags.csv").astype({"Lens ID": str}).set_index("Lens ID")
ids = D5["Lens ID"].astype(str)
CORP = {"keyword": np.ones(len(D5), bool)}
for n in ("title_lexicon", "title_abstract_lexicon"): CORP[n] = ids.map(flags[n]).to_numpy() == 1
year, jr = pd.factorize(D5.year)[0], pd.factorize(D5.jr)[0]
num = D5[["lac", "lref"]].to_numpy(float)
bins = pd.get_dummies(D5.ac_bin.astype(int), drop_first=True).to_numpy(float)
types = pd.get_dummies(D5.pt, drop_first=True).to_numpy(float)
oa, y = D5.oa.to_numpy(float)[:, None], D5.c5.to_numpy(float)[:, None]
SP = {"Year FE": ([], False), "+ Citations, references": ([num], False), "+ Citation bins": ([bins], False),
      "+ Bins, type, citations, references": ([bins, types, num], False), "Journal FE + citations, references": ([num], True)}
M = {k: np.hstack([y, oa] + v[0]) for k, v in SP.items()}

def gap(mask, mult, spec):
    w = mult[jr[mask]]; keep = w > 0; w = w[keep]
    Z = M[spec][mask][keep].copy()
    groups = [year[mask][keep]] + ([pd.factorize(jr[mask][keep])[0]] if SP[spec][1] else [])
    den = [np.maximum(np.bincount(g, weights=w), 1e-12) for g in groups]
    for _ in range(100000):
        delta = 0.0
        for g, d in zip(groups, den):
            for j in range(Z.shape[1]):
                m = np.bincount(g, weights=w * Z[:, j], minlength=len(d)) / d; Z[:, j] -= m[g]; delta = max(delta, np.abs(m).max())
        if len(groups) == 1 or delta < 1e-7: break
    else: raise RuntimeError("no convergence")
    s = np.sqrt(w)[:, None]
    return np.linalg.lstsq(Z[:, 1:] * s, Z[:, 0] * s[:, 0], rcond=None)[0][0] * 100

J = jr.max() + 1; one = np.ones(J)
keys = [(c, s) for c in CORP for s in SP]
point = {k: gap(CORP[k[0]], one, k[1]) for k in keys}
for k, v in ((("keyword", "Year FE"), 3.362), (("title_lexicon", "Year FE"), 2.071),
             (("title_lexicon", "Journal FE + citations, references"), 2.118)):
    if abs(point[k] - v) > 0.005: raise SystemExit(f"reproduction check FAILED {k}: {point[k]:.3f} vs {v}")
print("reproduction check passed")
rng = np.random.default_rng(SEED); bs = {k: np.empty(NB) for k in keys}
for b in range(NB):
    mult = np.bincount(rng.integers(0, J, J), minlength=J).astype(float)
    for k in keys: bs[k][b] = gap(CORP[k[0]], mult, k[1])
    if (b + 1) % 50 == 0: print("bootstrap", b + 1, flush=True)
q = lambda a: np.percentile(a, [2.5, 97.5])
A = pd.DataFrame([(c, s, point[c, s], *q(bs[c, s]), int(CORP[c].sum())) for c, s in keys], columns=["corpus", "spec", "pp", "lo", "hi", "papers"])
save(A, "A_gaps.csv", "A. Gap by corpus and strategy")
rows = []
for c in list(CORP)[1:]:
    for s in SP:
        rows.append((f"{c} - keyword", s, point[c, s] - point["keyword", s], *q(bs[c, s] - bs["keyword", s])))
save(pd.DataFrame(rows, columns=["contrast", "spec", "diff_pp", "lo", "hi"]), "B_differences.csv", "B. Paired differences between corpora")

fig, ax = plt.subplots(figsize=(8, 5)); ax.axvspan(-2, 2, color="0.9", label="±2 points"); ax.axvline(0, color="0.5", lw=.8)
names = {"keyword": "Keyword retrieval", "title_lexicon": "Title rule (validated)", "title_abstract_lexicon": "Title + abstract rule"}
for i, (c, mk) in enumerate(zip(CORP, "os^")):
    d = A[A.corpus == c]; pos = np.arange(len(SP)) + (i - 1) * .22
    ax.errorbar(d.pp, pos, xerr=[d.pp - d.lo, d.hi - d.pp], fmt=mk, capsize=2, label=names[c])
ax.set_yticks(range(len(SP)), list(SP)); ax.invert_yaxis(); ax.set_xlabel("OA minus closed, percentage points (95% CI)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.4, -.13), ncol=2); fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(OUT / f"Figure_gaps.{e}", dpi=600, bbox_inches="tight")

R = OUT / "release"; shutil.rmtree(R, ignore_errors=True)
for d in ("code", "labels", "results"): (R / d).mkdir(parents=True)
for f in ("v20_mlr.py", "v22_refine.py", "v24_validate.py", "v25_final.py", "v26_release.py"):
    if (base / f).exists(): shutil.copy(base / f, R / "code" / f)
    else: print("MISSING code:", f)
for f in ("v21/C_scope_sample", "v22/C_holdout_to_label", "v22/C_holdout_key", "v22/D_scope_flags",
          "v24/pilot_A", "v24/pilot_B", "v24/V_coder1", "v24/V_coder2", "v24/V_key"):
    p = base / f"outputs_R1_{f}.csv"
    if not p.exists(): print("MISSING label:", f); continue
    d = pd.read_csv(p)
    keep = [c for c in d.columns if c in ("Lens ID", "in_scope", "selected", "title_lexicon", "title_abstract_lexicon", "classifier")]
    d[keep].to_csv(R / "labels" / (f.replace("/", "_") + ".csv"), index=False)
for f in ("A_gaps.csv", "B_differences.csv", "Figure_gaps.pdf"): shutil.copy(OUT / f, R / "results" / f)
(R / "CODING_RULES.md").write_text("""# Scope coding rules (read title and abstract)
1 = the research question concerns movement of people or goods, or the design, operation, safety or
environmental impact of vehicles, transport infrastructure or transport systems.
0 = physical, chemical or biological transport, or transportation mentioned only as a possible application.
Borderline: pavement/bridge materials and vehicular networks = 1; batteries/engines = 1 only if the vehicle
context is the research question; aircraft/ship materials and oil/gas pipelines = 0.
""")
(R / "README.md").write_text("""# Replication package
Order: v20 (data definitions), v22 (term rules), v24 (validation), v25 (final analyses), v26 (contrasts, figure).
Raw Lens records are not redistributed; records are identified by Lens ID. Scripts also need
data_R1/papers_unique and outputs_R1_v7/paper_family_links.csv.gz, built from a Lens export.
The classifier in v22 and the first two labelling rounds were not retained (low inter-round agreement).
""")
(R / "requirements.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
(R / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(R).as_posix()}\n" for p in sorted(R.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"))
shutil.make_archive(str(OUT / "replication_package"), "zip", R)
print("\nDONE ->", OUT)
