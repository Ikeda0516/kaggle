#!/usr/bin/env python3
"""11-25 H-STACK-SUB (PLAN.md): fit the EXP-082 stacker (formula mode, 5 seeds 10..14) on ALL 700 cv2a+cv2b molecules and save it as JSON
(features in order, train mean/sd, each net's weights) for the submission cell (tools/mknb.py --post stack).
Also scores the saved model with numpy only (as the cell does) on cv2a/cv2b/np2b2f features built by tools/stackfeat.py and checks that it
equals torch's output, so the cell's arithmetic is the trained model's.
usage: stack_train.py OUT.json"""

import glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/mnt/c/Users/xlq/large/kg/casmi/tools")
sys.path.insert(0, "/mnt/c/Users/xlq/large/kg/casmi/exp/2026-11-24")
os.environ["STACK_NOFL"] = "1"
import stack as ST, stackfeat as F, stack505 as S5, torch

SEEDS = range(10, 15)


def np_score(W, X):
    """the cell's scorer: mean over nets of the within-molecule z (z applied later per molecule) -> raw per-net scores"""
    Z = (X - np.array(W["mu"])) / np.array(W["sd"])
    out = []
    for n in W["nets"]:
        h = Z @ np.array(n["w1"]).T + np.array(n["b1"])
        h = (
            0.5
            * h
            * (1 + np.vectorize(__import__("math").erf)(h / np.sqrt(2)))
        )  # exact GELU
        out.append((h @ np.array(n["w2"]).T + np.array(n["b2"])).ravel())
    return out


if __name__ == "__main__":
    d = pd.concat([S5.build("cv2a"), S5.build("cv2b")], ignore_index=True)
    skip = {
        "mol",
        "molecule_id",
        "cv",
        "set",
        "group",
        "cand",
        "y",
        "rank",
        "top1_formula",
    }
    feats = [c for c in d.columns if c not in skip and d[c].dtype != object]
    d[feats] = d[feats].astype(float)
    miss = [c for c in feats if d[c].isna().any()]
    for c in miss:
        d[f"{c}_na"] = d[c].isna().astype(float)
    feats += [f"{c}_na" for c in miss]
    X = F.matrix(d, feats)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    _, gid = np.unique(d["mol"].astype(str).to_numpy(), return_inverse=True)
    W = dict(
        feats=feats,
        mu=mu.tolist(),
        sd=sd.tolist(),
        seeds=list(SEEDS),
        mode="formula",
        nets=[],
    )
    tor = []
    for s in SEEDS:
        net = ST._fit((X - mu) / sd, d["y"].to_numpy(), gid, 300, s)
        sdict = {
            k: v.detach().numpy().tolist() for k, v in net.state_dict().items()
        }
        W["nets"].append(
            dict(
                w1=sdict["0.weight"],
                b1=sdict["0.bias"],
                w2=sdict["2.weight"],
                b2=sdict["2.bias"],
            )
        )
        with torch.no_grad():
            tor.append(
                net(torch.as_tensor((X - mu) / sd, dtype=torch.float32))
                .squeeze(-1)
                .numpy()
            )
    mine = np_score(W, X)
    print(
        "numpy scorer equals torch:",
        all(np.allclose(a, b, atol=1e-4) for a, b in zip(mine, tor)),
        "| features",
        len(feats),
    )
    json.dump(W, open(sys.argv[1], "w"))
    print("saved", sys.argv[1], os.path.getsize(sys.argv[1]) // 1024, "KB")
