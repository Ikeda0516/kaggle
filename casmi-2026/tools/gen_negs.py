#!/usr/bin/env python3
"""Generated hard negatives for FLARE (11-18 H-FLARE-GN, PLAN.md).

Class-3 candidates (exp/2026-11-16/gen1.py) are one-step edits of DB structures, so the right answer competes with the same edit made at
another position of the same parent. FLARE was trained only against DB structures of the same mass (research C-2: same-mass negatives).
Here every training structure gets up to --nper same-formula edits of itself (a substituent moved, a methyl hopping between O/N/C, a double
bond / carbonyl / hydroxyl moved: two rules of tools/derive.py with opposite mass), which are not the structure itself (metric key).
`flare.py train --gen_k N` then puts N of them among each spectrum's K negatives (fallback: the usual random ones).

  gen_negs.py build [--nper 4 --nproc 14]   -> $CASMI_WORK/gen_negs.npz (ptr, x, eptr, e: graphs of tools/flare.py; off: per row of
                                               structs.parquet) and gen_negs.parquet (struct, smiles)  (CPU)
Tests: tests/test_gen_negs.py."""

import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F

D = F.D
SAME = [
    ("O-demethyl", "O-methyl"),
    ("N-demethyl", "N-methyl"),
    ("C-demethyl", "C-methyl"),
    ("dehydroxyl", "hydroxyl"),
    ("deacetyl", "acetyl"),
    ("dehexosyl", "hexosyl"),
    ("dedeoxyhexosyl", "deoxyhexosyl"),
    ("depentosyl", "pentosyl"),
    ("N-demethyl", "O-methyl"),
    ("O-demethyl", "N-methyl"),
    ("O-demethyl", "C-methyl"),
    ("C-demethyl", "O-methyl"),
    ("reduce-CC", "desaturate"),
    ("reduce-CO", "oxidize-OH"),
    ("dehydrate", "hydrate"),
]  # = the formula-preserving pairs of gen1.py


def edits(smiles, nmax=4, seed=0, per=6):
    """-> up to nmax SMILES with the same formula as `smiles` and another metric key (deterministic for a seed)"""
    import derive as G, metric as M
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None or m.GetNumHeavyAtoms() < 3:
        return []
    f = CalcMolFormula(m)
    own = M.ik14(smiles)
    prods = set()
    for r1, r2 in SAME:
        for mid in G.apply_rule(smiles, r1, per):
            prods.update(G.apply_rule(mid, r2, per))
    cand = sorted(prods)
    np.random.default_rng(seed).shuffle(cand)
    out, seen = [], {own}
    for s in cand[: 6 * nmax]:  # bounded work per structure
        x = Chem.MolFromSmiles(s)
        if x is None or CalcMolFormula(x) != f:
            continue
        k = M.ik14(s)
        if k is None or k in seen:
            continue
        seen.add(k)
        out.append(s)
        if len(out) == nmax:
            break
    return out


def merge_graphs(a, b):
    """graphs b appended after graphs a (rows of b get indices len(a) ..)"""
    return dict(
        ptr=np.concatenate(
            [a["ptr"], np.asarray(b["ptr"])[1:] + a["ptr"][-1]]
        ),
        x=np.concatenate([a["x"], b["x"]]),
        eptr=np.concatenate(
            [a["eptr"], np.asarray(b["eptr"])[1:] + a["eptr"][-1]]
        ),
        e=np.concatenate([a["e"], b["e"]]),
    )


def draw(structs, off, base, n, fallback, rng):
    """for each struct: up to n of its generated rows (base + index), the rest from fallback[i] (in order) -> [len(structs), n]"""
    out = np.array(fallback[:, :n], copy=True)
    for i, s in enumerate(structs):
        a, b = int(off[s]), int(off[s + 1])
        t = min(n, b - a)
        if t:
            out[i, :t] = base + a + rng.choice(b - a, t, replace=False)
            out[i, t:] = fallback[i, t:n]
    return out


_ARGS = {}


def _one(i):
    import flare as L

    s = _ARGS["smi"][i]
    e = edits(s, _ARGS["nper"], seed=i)
    return i, e, [L.graph_of(x) for x in e]


def build(a):
    import flare as L

    st = pd.read_parquet(f"{D}/structs.parquet")
    _ARGS.update(smi=st.smiles.tolist(), nper=a.nper)
    t0 = time.time()
    res = [None] * len(st)
    it = (
        map(_one, range(len(st)))
        if a.nproc == 1
        else Pool(a.nproc).imap_unordered(_one, range(len(st)), chunksize=64)
    )
    for j, (i, e, g) in enumerate(it):
        res[i] = (e, g)
        if j % 20000 == 0:
            print(f"  {j}/{len(st)} {time.time() - t0:.0f} s", flush=True)
    cnt = np.array([len(r[0]) for r in res])
    off = np.concatenate([[0], np.cumsum(cnt)])
    gs = [g for r in res for g in r[1]]
    pk = (
        L.pack(gs)
        if gs
        else dict(
            ptr=np.zeros(1, np.int64),
            x=np.zeros((0, 7), np.int8),
            eptr=np.zeros(1, np.int64),
            e=np.zeros((0, 2), np.int16),
        )
    )
    np.savez(f"{D}/gen_negs.npz.tmp.npz", off=off, **pk)
    os.replace(f"{D}/gen_negs.npz.tmp.npz", f"{D}/gen_negs.npz")
    pd.DataFrame(
        {
            "struct": np.repeat(np.arange(len(st)), cnt),
            "smiles": [s for r in res for s in r[0]],
        }
    ).to_parquet(f"{D}/gen_negs.parquet", index=False)
    print(
        f"GEN_NEGS {off[-1]} edits for {len(st)} structures ({(cnt > 0).mean():.3f} with any, mean {cnt.mean():.2f}), {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--nper", type=int, default=4)
    ap.add_argument("--nproc", type=int, default=14)
    a = ap.parse_args(argv)
    {"build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
