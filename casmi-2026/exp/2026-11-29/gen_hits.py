"""H-GENHIT: how often does the P5 generator make an unseen answer?

PLAN.md 11-29. For the finished 0.505 runs, the molecules whose answer
is not in the generator's own table (the v4g pool): is the answer among
the generated structures, and where?
usage: gen_hits.py RUN_ROOT WORK OUT.parquet SET [SET ...]
Run on DL-BoxII (the JSON files come from a public notebook: data only).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import metric  # noqa: E402  (the repository is not a package)

NATURAL = ("N2", "N3", "A1", "A2", "B1")


def answers(work, name):
    """Return the answer table of a set."""
    base = name.replace("lf3", "")
    base = "np2b2" if base.startswith("np2b2") else base
    a = pd.read_parquet(work / f"chain/ans_{base}.parquet")
    a["molecule_id"] = a.molecule_id.astype(str)
    return a


def one(mol, key):
    """Return (n generated, hit, base rank of the hit, is marked)."""
    gen = mol.get("gen", [])
    keys = [str(g[0]) for g in gen]
    hit = key in keys
    if not hit:
        hit = any(metric.ik14(str(g[1])) == key for g in gen)
    rank, marked = 0, 0
    if hit:
        for i, row in enumerate(mol.get("base", []), 1):
            same = str(row[1]) == key or metric.ik14(str(row[0])) == key
            if same:
                rank, marked = i, int(row[2])
                break
    return len(gen), int(hit), rank, marked


def main():
    """Write one row per molecule outside the pool."""
    root, work, out = (Path(x) for x in sys.argv[1:4])
    pool = pd.read_parquet(work / "pool/pool_meta.parquet")
    col = [c for c in pool.columns if "key" in c.lower()][0]
    known = set(pool[col].astype(str))
    print("pool", len(known), "keys, column", col, flush=True)
    rows = []
    for name in sys.argv[4:]:
        f = root / f"{name}.json"
        if not f.exists():
            print(name, "no file")
            continue
        mols = json.loads(f.read_text())["molecules_data"]
        a = answers(work, name)
        for m, key, group in zip(
            a.molecule_id, a.ik14c, a["set"], strict=True
        ):
            if m not in mols:
                continue
            inside = key in known
            n, hit, rank, marked = (
                one(mols[m], key)
                if not inside
                else (
                    len(mols[m].get("gen", [])),
                    0,
                    0,
                    0,
                )
            )
            rows.append(
                dict(
                    cv=name,
                    molecule_id=m,
                    key=key,
                    set=group,
                    in_pool=inside,
                    n_gen=n,
                    hit=hit,
                    rank=rank,
                    marked=marked,
                )
            )
        print(name, len(mols), flush=True)
    t = pd.DataFrame(rows)
    t.to_parquet(out, index=False)
    t = t.drop_duplicates("key")
    t["nat"] = t["set"].isin(NATURAL)
    t["g"] = np.where(t["hit"] & (t["rank"] > 0), 1 / t["rank"].clip(3), 0)
    t.loc[t["rank"] > 25, "g"] = 0
    print(t.groupby(["set", "in_pool"]).size().unstack(fill_value=0))
    for nat, x in t[~t.in_pool].groupby("nat"):
        rng = np.random.default_rng(0)
        g = x.g.to_numpy()
        se = g[rng.integers(0, len(g), (2000, len(g)))].mean(1).std()
        print(
            f"natural={nat} n {len(x)} hits {x.hit.sum()} "
            f"in base {int((x['rank'] > 0).sum())} "
            f"g {g.mean():.4f} se {se:.4f} n_gen {x.n_gen.mean():.0f}"
        )
        print(x[x.hit == 1][["cv", "set", "rank", "marked"]].to_string())


if __name__ == "__main__":
    main()
