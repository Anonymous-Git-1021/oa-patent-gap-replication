# Retained vs excluded records under the title-term rule (run with BASE=<project dir>)
import os
from pathlib import Path
src = (Path(os.environ["BASE"]) / "v26_release.py").read_text()
exec(src[:src.index("J = jr.max() + 1")])
T = CORP["title_lexicon"]; J = jr.max() + 1; one = np.ones(J)
print(D5.assign(kept=T).groupby("kept")[["oa", "c5"]].mean().mul(100).round(1))
pt = {s: (gap(T, one, s), gap(~T, one, s)) for s in SP}
rng = np.random.default_rng(SEED); bs = {s: np.empty((500, 2)) for s in SP}
for b in range(500):
    mult = np.bincount(rng.integers(0, J, J), minlength=J).astype(float)
    for s in SP: bs[s][b] = gap(T, mult, s), gap(~T, mult, s)
for s in SP:
    a, c = pt[s]; lo, hi = np.percentile(bs[s][:, 0] - bs[s][:, 1], [2.5, 97.5])
    print(f"{s}: kept {a:.2f} | excluded {c:.2f} | diff {a - c:.2f} [{lo:.2f}, {hi:.2f}]")
