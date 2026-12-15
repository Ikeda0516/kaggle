"""12-14 23:4x: the public 0.535 notebook (cosmorin, W3 rule, published 12-14 ~20:13 JST): what N copies do to the medal odds of the selected pair. Report only.
  tools/dock.sh run python exp/2026-12-15/w3_block.py RR.json
mean = the copies' true Private advantage over the 0.532 block, 0.08 = SD per molecule (its rank-1 moves; the author's own 382-molecule proxy was -0.0031)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-14"))
import medal3 as S  # noqa: E402

M = S.M
if __name__ == "__main__":
    M.RR = sys.argv[1]
    lb = str(sorted(Path(M.LB).parent.glob("lb_*.json"))[-1])
    box, ev, w = M.load()
    sc = np.array([r[3] for r in json.load(open(lb))])
    print(Path(lb).name, len(sc))
    for own, kw in (("central", {}), ("own stages are noise", dict(flip=0.5))):
        for n, mu in ((0, 0), (100, 0.0), (100, 0.002), (300, 0.0), (300, 0.002), (600, 0.0), (600, 0.002)):
            x = dict(new_block=(n, mu, 0.08)) if n else {}
            r = M.sim(box, ev, w, sc, S.A, S.O, draws=3000, rng=np.random.default_rng(0), base2="nostratneon", **{**S.BASE, **kw, **x})
            print(f"{own:22s} copies {n:4d} mean {mu:+.3f}: medal {r['bronze']:.2f} silver+ {r['silver']:.2f} | rank {r['rank']}", flush=True)
