#!/usr/bin/env python3
"""11-28 H-COMBO (PLAN.md): the chain-setting arms of one multi-arm run (base, c, cx1, cx2) alone and with the contrastive re-rank on top
(tools/contrast.py, keep and drop), each paired per molecule with the run's base arm (molecule bootstrap SE).
Inputs: work/chain/ma/sub_<TAG>_<arm>_<SET>.csv (lane_multi.sh / lane_lf3_multi.sh), the run's evidence work/chain/ev/w<TAG>_<SET>/
neural_ours.parquet (fetched from the run directory), queries work/cv/comp_tests/<set>_test.parquet, answers work/chain/ans_<set>.parquet.
usage: combo_arms.py TAG MODEL_DIR SET[,SET...]    SET: b1n nk2f np3 np2b2f cv2alf3 cv2blf3   -> oof/comboarms_<TAG>.parquet, ARM lines"""

import os, sys
import numpy as np, pandas as pd

R = "/mnt/c/Users/xlq/large/kg/casmi"
sys.path[:0] = [f"{R}/tools", f"{R}/exp/2026-11-28"]
import contrast as CT, ct_eval as CE

ARMS = ("base", "c", "cx1", "cx2")
MAIN = ("b1n", "nk2f", "np3", "np2b2f")


def main():
    tag, md = sys.argv[1], sys.argv[2]
    sets = sys.argv[3].split(",")
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CT.load_all(md, device=dev)
    rng = np.random.default_rng(0)
    rows = []
    for S in sets:
        ss = S.replace("lf3", "")
        A = "np2b2" if ss.startswith("np2b2") else ss
        ours = pd.read_parquet(
            f"{CE.C}/ev/w{tag}_{S}/neural_ours.parquet",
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
        t = {}
        for arm in ARMS:
            p = f"{CE.C}/ma/sub_{tag}_{arm}_{S}.csv"
            if not os.path.exists(p):
                print(f"ARM {tag} {S} {arm}: no file")
                continue
            sub = pd.read_csv(p)
            sub.columns = ["molecule_id", "smiles"] + list(sub.columns[2:])
            sub["molecule_id"] = sub.molecule_id.astype(str)
            sub = sub[["molecule_id", "smiles"]]
            t[arm] = CE.rr(sub, ans)
            for mode in ("keep", "drop"):
                t[f"{arm}+ct{mode}"] = CE.rr(
                    CT.apply(
                        sub, ours, q, model, lam=CT.LAM, device=dev, mode=mode
                    ),
                    ans,
                )
        T = pd.DataFrame(t).fillna(0.0)
        T["molecule_id"] = T.index
        T["set"] = T.molecule_id.map(grp)
        T["cv"] = S
        rows.append(T.reset_index(drop=True))
        for k in [
            c
            for c in T.columns
            if c not in ("base", "molecule_id", "set", "cv")
        ]:
            d = T[k] - T["base"]
            print(
                f"ARM {tag} {S:8s} {k:12s} base {T['base'].mean():.4f} new {T[k].mean():.4f} d %+.4f se %.4f up {(d > 0).sum()} dn {(d < 0).sum()}"
                % CE.bs(d, rng),
                flush=True,
            )
    T = pd.concat(rows, ignore_index=True)
    T.to_parquet(f"{R}/oof/comboarms_{tag}.parquet", index=False)
    M = T[T.cv.isin(MAIN)]
    if len(M):
        for k in [
            c
            for c in T.columns
            if c not in ("base", "molecule_id", "set", "cv")
        ]:
            d = M[k] - M["base"]
            print(
                f"ARM {tag} MAIN {k:12s} n {len(M)} d %+.4f se %.4f"
                % CE.bs(d.fillna(0), rng)
            )


if __name__ == "__main__":
    main()
