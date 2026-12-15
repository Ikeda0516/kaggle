#!/usr/bin/env python3
"""11-28 Trust CV v4 main number (PLAN.md 14:43): class prior 0.20 / 0.45 / 0.35, NP layers weighted inside each class.
Input: a per-molecule parquet with columns molecule_id, cv (set: np3 np2b2f nk2f b1n cv2a_lf3 cv2b_lf3 / cv2alf3 ...), set (group: A1 A2 C3 N2 N3
K2 B1), rr_<base>, rr_<new>.   usage: tcv4.py FILE BASECOL NEWCOL[,NEWCOL...]"""

import sys, numpy as np, pandas as pd

PARTS = [
    (
        "c1_A1",
        0.20 * 0.5,
        lambda t: t.cv.str.startswith("cv2") & (t.set == "A1"),
    ),
    ("c1_b1n", 0.20 * 0.5, lambda t: t.cv == "b1n"),
    (
        "c2_NP",
        0.45 * 0.75,
        lambda t: (
            (t.cv.isin(["np3", "np2b2f"]) & (t.set == "N2"))
            | (t.cv.str.startswith("cv2") & (t.set == "A2"))
        ),
    ),
    ("c2_nk2f", 0.45 * 0.25, lambda t: t.cv == "nk2f"),
    (
        "c3",
        0.35,
        lambda t: (
            ((t.cv == "np3") & (t.set == "N3"))
            | (t.cv.str.startswith("cv2") & (t.set == "C3"))
            | (t.cv == "nkf")
        ),
    ),
]


def main():
    t = pd.read_parquet(sys.argv[1])
    base = sys.argv[2]
    rng = np.random.default_rng(0)
    for new in sys.argv[3].split(","):
        d = (t[new] - t[base]).to_numpy()
        parts = [(n, w, d[f(t).to_numpy()]) for n, w, f in PARTS]
        parts = [(n, w, x) for n, w, x in parts if len(x)]
        W = sum(w for _, w, _ in parts)
        m = sum(w * x.mean() for _, w, x in parts) / W
        bs = [
            sum(w * rng.choice(x, len(x)).mean() for _, w, x in parts) / W
            for _ in range(2000)
        ]
        print(
            f"TCV4 {new} - {base}: {m:+.4f} se {np.std(bs):.4f} | "
            + " ".join(f"{n}({len(x)}) {x.mean():+.4f}" for n, w, x in parts)
        )


if __name__ == "__main__":
    main()
