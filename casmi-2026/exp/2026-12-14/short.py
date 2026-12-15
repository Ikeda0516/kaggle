"""12-14 Task 4: which box lists are shorter than 25 (read only)."""
import collections

import pandas as pd

K = "/home/yuma/kg/casmi/work/"
a = pd.read_parquet(K + "chain/ans_np3.parquet")
mx = set(a.molecule_id[a.multiplex.astype(bool)].astype(str))
for t in ("s531neonpc", "n524neonpc"):
    for s in ("np2b2f", "np3", "nk2f", "nkf", "ev250x"):
        d = pd.read_csv(f"{K}endgame/full/{t}@{s}.csv", dtype=str, keep_default_na=False)
        if s == "np3":
            print("multiplex in np3", int(d.molecule_id.isin(mx).sum()), "of them short", int((d[d.molecule_id.isin(mx)].smiles.str.split(";").map(len) < 25).sum()))
            d = d[~d.molecule_id.isin(mx)]
        n = d.smiles.str.split(";").map(len)
        print(t, s, len(d), "short", int((n < 25).sum()), sorted(collections.Counter(n).items())[:8], d[n < 4].head(2).values.tolist())
