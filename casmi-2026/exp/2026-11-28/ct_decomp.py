#!/usr/bin/env python3
"""11-28 H-CONTRAST-SUB decomposition: how much of the research run's gain (drop mode) comes from dropping the candidates the chain added
after scoring (not in neural_ours) and how much from the contrastive score. Arms, each paired with the chain:
  drop0   = drop mode, lam 0 (the chain's order of its scored candidates only: the drop effect alone)
  drop    = drop mode, lam 0.25 (the research run's list)
  keep    = keep mode, lam 0.25 (the late candidates stay in place)
and drop - drop0 (the contrastive score's own effect inside the drop list).
usage: ct_decomp.py MODEL_DIR TAG [SETS]   -> oof/ctdec_<TAG>.parquet and DEC lines"""

import sys
import numpy as np, pandas as pd

R = "/mnt/c/Users/xlq/large/kg/casmi"
sys.path[:0] = [f"{R}/tools", f"{R}/exp/2026-11-28"]
import contrast as CT, ct_eval as CE


def main():
    md, tag = sys.argv[1], sys.argv[2]
    sets = sys.argv[3].split(",") if len(sys.argv) > 3 else list(CE.SETS)
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CT.load_all(md, device=dev)
    rng = np.random.default_rng(0)
    rows = []
    arms = {
        "drop0": ("drop", 0.0),
        "drop": ("drop", CT.LAM),
        "keep": ("keep", CT.LAM),
    }
    for S in sets:
        tg, ss, A = CE.SETS[S]
        sub = pd.read_csv(f"{CE.C}/sub_{tg}_{ss}.csv")
        sub.columns = ["molecule_id", "smiles"] + list(sub.columns[2:])
        sub["molecule_id"] = sub.molecule_id.astype(str)
        ours = pd.read_parquet(
            f"{CE.C}/ev/w{tg}_{ss}/neural_ours.parquet",
            columns=["molecule_id", "smiles", "metric_key"],
        )
        CE._K.update(
            {
                a: b
                for a, b in zip(ours.smiles, ours.metric_key)
                if isinstance(b, str) and len(b) == 14
            }
        )
        q = pd.read_parquet(f"{CE.Q}/{ss}_test.parquet")
        a = pd.read_parquet(f"{CE.C}/ans_{A}.parquet")
        a["molecule_id"] = a.molecule_id.astype(str)
        ans = dict(zip(a.molecule_id, a.ik14c))
        grp = dict(zip(a.molecule_id, a.set))
        t = pd.DataFrame(dict(rr_chain=CE.rr(sub, ans)))
        for k, (mode, lam) in arms.items():
            t[f"rr_{k}"] = CE.rr(
                CT.apply(
                    sub[["molecule_id", "smiles"]],
                    ours,
                    q,
                    model,
                    lam=lam,
                    device=dev,
                    mode=mode,
                ),
                ans,
            ).reindex(t.index)
        t = t.fillna(0.0)
        t["molecule_id"] = t.index
        t["set"] = t.molecule_id.map(grp)
        t["cv"] = S
        rows.append(t.reset_index(drop=True))
        for k in arms:
            d = t[f"rr_{k}"] - t.rr_chain
            print(
                f"DEC {tag} {S:9s} {k:6s} d %+.4f se %.4f up {(d > 0).sum()} dn {(d < 0).sum()}"
                % CE.bs(d, rng),
                flush=True,
            )
        d = t.rr_drop - t.rr_drop0
        print(
            f"DEC {tag} {S:9s} drop-drop0 d %+.4f se %.4f up {(d > 0).sum()} dn {(d < 0).sum()}"
            % CE.bs(d, rng),
            flush=True,
        )
    T = pd.concat(rows, ignore_index=True)
    T.to_parquet(f"{R}/oof/ctdec_{tag}.parquet", index=False)
    M = T[T.cv.isin(("np3", "np2b2f", "nk2f", "b1n"))]
    for k in arms:
        d = M[f"rr_{k}"] - M.rr_chain
        print(
            f"DEC {tag} MAIN {k:6s} n {len(M)} d %+.4f se %.4f" % CE.bs(d, rng)
        )
    d = M.rr_drop - M.rr_drop0
    print(f"DEC {tag} MAIN drop-drop0 d %+.4f se %.4f" % CE.bs(d, rng))


if __name__ == "__main__":
    main()
