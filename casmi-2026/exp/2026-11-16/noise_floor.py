"""11-16 (past_comp E-14; novozymes `376807`, ICR): how a difference between two rankings would LOOK on the leaderboard's sample sizes.
From two per-molecule reciprocal-rank files (same molecules): the mean difference d, and for a Public-like draw of n_pub molecules and a
Private-like draw of n_priv molecules (without replacement from the CV molecules, 5,000 draws) the SD of the observed difference and the
probability that the sample shows the wrong sign. A difference well inside the Public SD cannot be confirmed or refuted by the Public LB.
Run: tools/dock.sh run python exp/2026-11-16/noise_floor.py A.parquet:col B.parquet:col [--n_pub 125 --n_priv 275]"""

import argparse, numpy as np, pandas as pd


def load(spec):
    p, c = spec.rsplit(":", 1)
    d = pd.read_parquet(p)
    k = "mol" if "mol" in d.columns else "molecule_id"
    return d.set_index(k)[c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n_pub", type=int, default=125)
    ap.add_argument("--n_priv", type=int, default=275)
    a = ap.parse_args()
    x = load(a.a)
    y = load(a.b).reindex(x.index)
    d = (x - y).values
    rng = np.random.default_rng(0)
    out = [
        f"n {len(d)}  mean difference {d.mean():+.4f}  (a {x.mean():.4f}, b {y.mean():.4f})"
    ]
    for name, n in (("Public-like", a.n_pub), ("Private-like", a.n_priv)):
        n = min(n, len(d))
        m = np.array(
            [
                d[rng.choice(len(d), n, replace=len(d) < 2 * n)].mean()
                for _ in range(5000)
            ]
        )
        out.append(
            f"{name} (n {n}): SD of the observed difference {m.std():.4f}; P(wrong sign) {np.mean(np.sign(m) != np.sign(d.mean())):.2f}; one molecule = {1 / n:.4f}"
        )
    print("\n".join(out))


if __name__ == "__main__":
    main()
