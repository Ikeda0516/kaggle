"""12-14 Task 4 (docs/final_pick.md): the medal simulation (exp/2026-12-12/medal_mc2.py, weights corrected on 12-14) for the pairs of the decision table.

  tools/dock.sh run python exp/2026-12-14/medal3.py RR.json [LB.json]      report only
lin = the chance that a molecule where the lineages differ goes the other way on the test (as emax2). base2 = the public list the second pick's own stages stand on."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-12"))
import medal_mc2 as M  # noqa: E402

T, A, N, P, O = (x + "+netlib" for x in ("s531neontunepc", "s531neonpc", "n524neon", "n524neonpc", "nostratneonpc"))
PAIRS = [("author + nostrat", A, O, "nostratneon"), ("author + n524", A, N, "n524snap"), ("author + n524pc", A, P, "n524snap"), ("tuned + nostrat", T, O, "nostratneon"),
         ("tuned + n524", T, N, "n524snap"), ("author + tuned", A, T, "s531neon"), ("author twice", A, A, "s531neon")]
BASE = dict(c1=0.28, flip=0.25, brk=0.05, lam=0.5, sv=0.08, so=0.17, two=0.5, above_x=1.2, lin=0.25)
CASES = [("central", {}), ("the box is right", dict(flip=0.0, lin=0.0)), ("the lineages are equal", dict(lin=0.5)), ("s531 is the better lineage (Public)", dict(lin=0.75)), ("own stages are noise", dict(flip=0.5)), ("pubex does nothing", dict(pub=0.0)), ("both", dict(pub=0.0, flip=0.5)),
         ("new notebook, 500 copies, +0.004", dict(new_block=(500, 0.004, 0.10))), ("new notebook, 500 copies, +0.010", dict(new_block=(500, 0.010, 0.12)))]

if __name__ == "__main__":
    M.RR = sys.argv[1]
    M.LB = sys.argv[2] if len(sys.argv) > 2 else str(sorted(Path(M.LB).parent.glob("lb_*.json"))[-1])
    box, ev, w = M.load()
    scores = np.array([r[3] for r in json.load(open(M.LB))])
    print(Path(M.LB).name, len(scores), "teams")
    for name, kw in CASES:
        for pn, p1, p2, b2 in PAIRS:
            r = M.sim(box, ev, w, scores, p1, p2, draws=3000, rng=np.random.default_rng(0), base2=b2, **{**BASE, **kw})
            print(f"{name:36s} {pn:18s} medal {r['bronze']:.2f} silver+ {r['silver']:.2f} gold {r['gold']:.3f} | 1>block {r['p1_above']:.2f} 2>block {r['p2_above']:.2f} | rank {r['rank']}", flush=True)
