"""12-13 (docs/final_pick.md): E[max(Private1, Private2)] of the candidate pairs against the 0.532 block, on the same draws of 275 molecules.

  tools/dock.sh run python exp/2026-12-13/emax.py            report only; nothing is chosen from it
A list's points = block + lineage difference + own stages. Every moved molecule's sign is flipped with a probability: `own` for the stages
(0 = the box is right, 0.5 = noise), `lin` for s531 against n524. pubex is left out (the same gain in every pair)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-12"))
import medal_mc2 as M  # noqa: E402

TUNED, AUTH, V3, N524 = "s531neontunepc+net", "s531neonpc+net", "s531neon+net", "n524neon+net"
PAIRS = [(TUNED, N524), (AUTH, N524), (TUNED, AUTH), (AUTH, V3), (TUNED, TUNED), (AUTH, AUTH)]
CASES = {"central: own 0.25, tuning 0.5, lineage 0.25": (0.25, 0.5, 0.25), "the box is right": (0, 0, 0), "our stages are noise": (0.5, 0.5, 0.25),
         "the lineages are equal": (0.25, 0.5, 0.5), "n524 is the better lineage": (0.25, 0.5, 0.75)}


def run(box, ev, w, own, tune, lin, c1=0.28, draws=20000, seed=0, n=M.N_PRIV):
    rng = np.random.default_rng(seed)
    v = {k: np.concatenate([M.arr(box, k), M.arr(ev, k)]) for k in ("s531neon", "n524snap", TUNED, AUTH, V3, N524)}
    got = {k: np.zeros(draws) for k in (TUNED, AUTH, V3, N524)}
    blk = np.zeros(draws)
    for t in range(draws):
        m1 = rng.binomial(n, c1)
        i = np.concatenate([rng.choice(len(box), n - m1, p=w), len(box) + rng.integers(0, len(ev), m1)])
        sgn = lambda p: np.where(rng.random(n) < p, -1, 1)  # noqa: E731
        fo, ft, fl = sgn(own), sgn(tune), sgn(lin)
        b = v["s531neon"][i]
        auth = b + (v[AUTH][i] - b) * fo
        blk[t] = b.mean()
        got[AUTH][t] = auth.mean()
        got[V3][t] = (b + (v[V3][i] - b) * fo).mean()
        got[TUNED][t] = (auth + (v[TUNED][i] - v[AUTH][i]) * ft).mean()
        s = v["n524snap"][i]
        got[N524][t] = (b + (s - b) * fl + (v[N524][i] - s) * fo).mean()
    return got, blk


def main():
    lb = sorted(Path(M.LB).parent.glob("lb_*.json"))[-1]
    M.LB = str(lb)
    box, ev, w = M.load()
    for name, c in CASES.items():
        got, blk = run(box, ev, w, *c)
        print(f"## {name}: alone " + ", ".join(f"{k} {1000 * (g - blk).mean():+.1f}" for k, g in got.items()), "(x 0.001 above the block)")
        for a, b in PAIRS:
            d = np.maximum(got[a], got[b]) - blk
            print(f"  {a:20s} + {b:20s} E[max] - block {1000 * d.mean():+.1f}  P(above the block) {np.mean(d > 1e-9):.2f}  P(+0.003 or more) {np.mean(d >= 0.003):.2f}")
    print("leaderboard", lb.name)
    sys.argv = ["x", "3000", "--nogrid"]
    M.main()


if __name__ == "__main__":
    main()
