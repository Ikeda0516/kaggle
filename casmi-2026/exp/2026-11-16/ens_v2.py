"""11-16 H-ENS1 (PLAN.md): the mean of several fingerprint models' molecule predictions (probabilities, or logits) as a new tag's
pred_{A,B,C}.npz, then judged by tools/cv2.py. Run: tools/dock.sh run python exp/2026-11-16/ens_v2.py OUT_TAG p|l TAG TAG ..."""

import os, sys, numpy as np

D = "/home/yuma/kg/casmi/work/fp"
out, how, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(f"{D}/{out}", exist_ok=True)
for name in ("A", "B", "C"):
    zs = [
        np.load(f"{D}/{t}/pred_{name}.npz", allow_pickle=False) for t in tags
    ]
    assert all((z["mol"] == zs[0]["mol"]).all() for z in zs)
    P = np.stack(
        [np.clip(z["prob"].astype(np.float64), 1e-4, 1 - 1e-4) for z in zs]
    )
    p = (
        P.mean(0)
        if how == "p"
        else 1 / (1 + np.exp(-np.log(P / (1 - P)).mean(0)))
    )
    np.savez(
        f"{D}/{out}/pred_{name}.npz",
        mol=zs[0]["mol"],
        key=zs[0]["key"],
        mass=zs[0]["mass"],
        prob=p.astype(np.float32),
    )
print(out, how, tags)
