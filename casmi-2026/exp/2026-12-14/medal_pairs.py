"""12-14 22:5x (user: "どうしてもメダルが欲しいです。"): the medal simulation for EVERY pair of the submitted versions, to see whether another pair is better for the medal itself.

  tools/dock.sh run python exp/2026-12-14/medal_pairs.py RR.json      report only; the same code and premises as medal3.py
Note: when the first of a pair is nostrat, its lineage difference is flipped together with its own stages (`flip`), as both are 0.25 in the central case."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import medal3 as S  # noqa: E402

M = S.M
V = {"author": (S.A, "s531neon"), "tuned": (S.T, "s531neon"), "nostrat": (S.O, "nostratneon"), "n524": (S.N, "n524snap")}

if __name__ == "__main__":
    M.RR = sys.argv[1]
    lb = str(sorted(Path(M.LB).parent.glob("lb_*.json"))[-1])
    box, ev, w = M.load()
    scores = np.array([r[3] for r in json.load(open(lb))])
    pairs = list(itertools.combinations(V, 2))
    print(Path(lb).name, len(scores), "teams; medal / silver+")
    print(f"{'':36s}" + "".join(f"{a + '+' + b:>18s}" for a, b in pairs))
    for name, kw in S.CASES:
        out = []
        for a, b in pairs:
            r = M.sim(box, ev, w, scores, V[a][0], V[b][0], draws=3000, rng=np.random.default_rng(0), base2=V[b][1], **{**S.BASE, **kw})
            out.append(f"{r['bronze']:.2f} / {r['silver']:.2f}")
        print(f"{name:36s}" + "".join(f"{x:>18s}" for x in out), flush=True)
