#!/usr/bin/env python3
"""11-28 H-CONTRAST-SUB (PLAN.md): the keyed-side check of tools/contrast.py. For each CV set, apply a trained model to the 0.505 chain's
list (work/chain/sub_<TAG>_<SET>.csv + ev/w<TAG>_<SET>/neural_ours.parquet, queries work/cv/comp_tests/<SET>_test.parquet) in both modes
(drop = the research run's list, keep = the chain's post-scoring candidates stay in place) at lam 0.25, and score against the answers
(paired with the chain, molecule bootstrap SE, per group).
usage: ct_eval.py MODEL_DIR TAG [SETS]   -> oof/ct_<TAG>.parquet (molecule_id, set, cv, rr_chain, rr_drop, rr_keep) and CT lines on stdout"""

import os, sys
import numpy as np, pandas as pd

sys.path.insert(
    0,
    os.path.join(
        os.environ.get("CASMI_REPO", "/mnt/c/Users/xlq/large/kg/casmi"),
        "tools",
    ),
)
import contrast as CT
from metric import ik14

C = "/home/yuma/kg/casmi/work/chain"
Q = "/home/yuma/kg/casmi/work/cv/comp_tests"
SETS = {
    "np3": ("505", "np3", "np3"),
    "np2b2f": ("505", "np2b2f", "np2b2"),
    "nk2f": ("505", "nk2f", "nk2f"),
    "b1n": ("505", "b1n", "b1n"),
    "cv2a_lf3": ("505lf3", "cv2a", "cv2a"),
    "cv2b_lf3": ("505lf3", "cv2b", "cv2b"),
}


_K = {}


def key(t):
    if t not in _K:
        _K[t] = ik14(t)
    return _K[t]


def rr(sub, ans):
    out = {}
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles.fillna("")):
        if m not in ans:
            continue
        k = [key(t.strip()) for t in str(v).split(";")[:25] if t.strip()]
        out[m] = 1.0 / (k.index(ans[m]) + 1) if ans[m] in k else 0.0
    return pd.Series(out, dtype=float)


def bs(d, rng, n=2000):
    d = np.asarray(d, float)
    return d.mean(), float(
        np.std([rng.choice(d, len(d)).mean() for _ in range(n)])
    )


def main():
    md, tag = sys.argv[1], sys.argv[2]
    sets = sys.argv[3].split(",") if len(sys.argv) > 3 else list(SETS)
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CT.load(md, device=dev)
    rng = np.random.default_rng(0)
    rows = []
    for S in sets:
        tg, ss, A = SETS[S]
        sub = pd.read_csv(f"{C}/sub_{tg}_{ss}.csv")
        sub.columns = ["molecule_id", "smiles"] + list(sub.columns[2:])
        sub["molecule_id"] = sub.molecule_id.astype(str)
        ours = pd.read_parquet(
            f"{C}/ev/w{tg}_{ss}/neural_ours.parquet",
            columns=["molecule_id", "smiles", "metric_key"],
        )
        _K.update(
            {
                s_: k_
                for s_, k_ in zip(ours.smiles, ours.metric_key)
                if isinstance(k_, str) and len(k_) == 14
            }
        )
        q = pd.read_parquet(f"{Q}/{ss}_test.parquet")
        a = pd.read_parquet(f"{C}/ans_{A}.parquet")
        a["molecule_id"] = a.molecule_id.astype(str)
        ans = dict(zip(a.molecule_id, a.ik14c))
        grp = dict(zip(a.molecule_id, a.set))
        r0 = rr(sub, ans)
        res = {
            mode: rr(
                CT.apply(
                    sub[["molecule_id", "smiles"]],
                    ours,
                    q,
                    model,
                    lam=CT.LAM,
                    device=dev,
                    mode=mode,
                ),
                ans,
            )
            for mode in ("drop", "keep")
        }
        t = pd.DataFrame(
            dict(
                rr_chain=r0,
                rr_drop=res["drop"].reindex(r0.index),
                rr_keep=res["keep"].reindex(r0.index),
            )
        ).fillna(0.0)
        t["molecule_id"] = t.index
        t["set"] = t.molecule_id.map(grp)
        t["cv"] = S
        rows.append(t.reset_index(drop=True))
        for mode in ("drop", "keep"):
            d = t[f"rr_{mode}"] - t.rr_chain
            m, se = bs(d, rng)
            print(
                f"CT {tag} {S:9s} {mode} n {len(t)} chain {t.rr_chain.mean():.4f} new {t[f'rr_{mode}'].mean():.4f} d {m:+.4f} se {se:.4f} up {(d > 0).sum()} dn {(d < 0).sum()}",
                flush=True,
            )
            for g, x in t.groupby("set"):
                if t.set.nunique() > 1:
                    dd = x[f"rr_{mode}"] - x.rr_chain
                    print(
                        f"CT {tag} {S:9s} {mode}   {g} n {len(x)} d %+.4f se %.4f"
                        % bs(dd, rng)
                    )
        d = t.rr_keep - t.rr_drop
        print(
            f"CT {tag} {S:9s} keep-drop d %+.4f se %.4f up {(d > 0).sum()} dn {(d < 0).sum()}"
            % bs(d, rng),
            flush=True,
        )
    T = pd.concat(rows, ignore_index=True)
    T.to_parquet(
        os.path.join(
            os.environ.get("CASMI_REPO", "/mnt/c/Users/xlq/large/kg/casmi"),
            f"oof/ct_{tag}.parquet",
        ),
        index=False,
    )
    for mode in ("drop", "keep"):
        d = T[f"rr_{mode}"] - T.rr_chain
        print(
            f"CT {tag} POOLED {mode} n {len(T)} d %+.4f se %.4f" % bs(d, rng)
        )
    d = T.rr_keep - T.rr_drop
    print(f"CT {tag} POOLED keep-drop d %+.4f se %.4f" % bs(d, rng))


if __name__ == "__main__":
    main()
