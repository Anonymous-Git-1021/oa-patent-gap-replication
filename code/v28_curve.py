import os, sys, re, hashlib
from pathlib import Path
step = sys.argv[1]; sys.argv = sys.argv[:1]
src = (Path(os.environ["BASE"]) / "v26_release.py").read_text()
exec(src[:src.index("J = jr.max() + 1")])
OUT = base / "outputs_R1_v28"
G = {"road": r"(?<!delivery )\bvehicles?\b|\bvehicular\b|\bhighways?\b|\bpavements?\b|\basphalt\b|\broads? (?:network|safety|traffic|transport|user|surface)|\bdrivers?\b|autonomous driving|driving (?:behavio|safety|cycle)|\bparking\b|\bpedestrians?\b|\bbicycl",
     "rail": r"\brailways?\b|\brail\b|high[- ]speed (?:train|rail)|\bsubway\b|\bmetro (?:line|station|system)",
     "air": r"\bairports?\b|\baviation\b",
     "water": r"\bmaritime\b|\bshipping\b|\bships?\b",
     "logistics": r"\bfreight\b|\blogistics\b",
     "general": r"\btraffic\b|public transit|urban transit|intelligent transport|transportation|travel (?:time|demand|behavio)"}
ANY = "|".join(G.values())
title = D5["Title"].fillna("").astype(str).str.lower()
text = title + " " + D5["Abstract"].fillna("").astype(str).str.lower()
journal = D5["Source Title"].fillna("").astype(str).str.lower()
has = lambda s, pat: s.str.contains(pat, regex=True).to_numpy()
terms = lambda s: s.str.findall(ANY).apply(lambda m: len({t.rstrip("s") for t in m})).to_numpy()
tn, an = terms(title), terms(text)
J_IN = r"transportation|\btransport\b|\btraffic\b|vehic|railway|\brail\b|highway|\broads?\b|pavement|maritime|shipping|aviation|logistics"
J_OUT = r"porous|phenomena|membrane|electron|\bions?\b|\bheat\b|\bmass\b|radiat|neutron|transport theory|statistical|molecular|drug|remote sensing|mechanical|preservation|\boil\b|biolog|abscisic|theoretical transport|medical|nondestructive|civil, transportation|metallurgy|^volume \d+:.*;"
jflag = has(journal, J_IN) & ~has(journal, J_OUT)
DEF = {"keyword (all)": np.ones(len(D5), bool), "title, 1+ term": has(title, ANY), "title, 2+ terms": tn >= 2,
       "title+abstract, 1+ term": has(text, ANY), "title+abstract, 2+ terms": an >= 2, "title+abstract, 3+ terms": an >= 3,
       "transport journals": jflag}
for g in G: DEF[f"title rule without {g}"] = has(title, "|".join(v for k, v in G.items() if k != g))
for n, col in (("title, 1+ term", "title_lexicon"), ("title+abstract, 1+ term", "title_abstract_lexicon")):
    if not np.array_equal(DEF[n], CORP[col]): raise SystemExit(f"check FAILED: {n} differs from v22 flags")
cited = D5.c5.to_numpy() == 1
S = pd.DataFrame([(n, int(m.sum()), int((m & cited).sum())) for n, m in DEF.items()], columns=["definition", "papers", "cited"])
code = hashlib.sha256((base / "v28_curve.py").read_bytes()).hexdigest()

if step == "list":
    save(S, "A_definitions.csv", "Definitions (no OA estimates)")
    D5[jflag]["Source Title"].value_counts().to_csv(OUT / "B_transport_journals.csv")
    (OUT / "frozen.sha256").write_text(code)
    print("\nReview B_transport_journals.csv, then run: run")
elif step == "run":
    f = OUT / "frozen.sha256"
    if not f.exists() or f.read_text() != code: raise SystemExit("script changed or 'list' not run: run 'list' again")
    NB = 500; J = jr.max() + 1; one = np.ones(J)
    DEF = {n: m for n, m in DEF.items() if (m & cited).sum() >= 100}
    keys = [(c, s) for c in DEF for s in SP]
    point = {k: gap(DEF[k[0]], one, k[1]) for k in keys}
    rng = np.random.default_rng(SEED); bs = {k: np.empty(NB) for k in keys}
    for b in range(NB):
        mult = np.bincount(rng.integers(0, J, J), minlength=J).astype(float)
        for k in keys: bs[k][b] = gap(DEF[k[0]], mult, k[1])
        if (b + 1) % 25 == 0: print("bootstrap", b + 1, flush=True)
    q = lambda a: np.percentile(a, [2.5, 97.5]); ref = "title, 1+ term"
    R = pd.DataFrame([(c, s, int(DEF[c].sum()), point[c, s], *q(bs[c, s]), point[c, s] - point[ref, s], *q(bs[c, s] - bs[ref, s])) for c, s in keys],
                     columns=["definition", "spec", "papers", "pp", "lo", "hi", "diff_vs_title", "diff_lo", "diff_hi"])
    save(R, "C_curve.csv", "Delineation curve")
    order = sorted(DEF, key=lambda n: DEF[n].sum()); x = np.arange(len(order))
    show = ["Year FE", "+ Citations, references", "Journal FE + citations, references"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, sharey=True)
    for ax, s in zip(axes, show):
        d = R[R.spec == s].set_index("definition").loc[order]
        ax.axhspan(-2, 2, color="0.9"); ax.axhline(0, color="0.5", lw=.8)
        ax.errorbar(x, d.pp, yerr=[d.pp - d.lo, d.hi - d.pp], fmt="o", capsize=2, color="k"); ax.set_title(s, fontsize=10); ax.set_ylabel("Gap (points)")
    axes[-1].set_xticks(x, [f"{n} ({DEF[n].sum():,})" for n in order], rotation=45, ha="right", fontsize=8); fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(OUT / f"Figure_curve.{e}", dpi=600, bbox_inches="tight")
    print("\nDONE ->", OUT)
else: raise SystemExit("usage: list | run")
