"""11-16: the public FPNet's logits of cv1's molecules (work/base/pubcmp/<name>.npz from tools/pub_fpnet_pred.py) as pred_{A,C}.npz in the
10k work directory (work_p10k/fp/<name>/), the layout tools/cv2.py and exp/2026-11-16/gen1.py read (mol, key, mass, prob, logit).
C holds cv1's 300 molecules only. Masses are our usual molecule masses (work/fp/fr_base_e8/pred_*.npz).
Run: tools/dock.sh run python exp/2026-11-16/pub_to_pred.py pub_5fold"""

import os, sys, numpy as np, pandas as pd

W = "/home/yuma/kg/casmi/work"
P10 = "/home/yuma/kg/casmi/work_p10k"
name = sys.argv[1]
ans = pd.read_parquet(f"{W}/cv/cvtest_cv1_answers.parquet")
z = np.load(f"{W}/base/pubcmp/{name}.npz", allow_pickle=False)
lg = dict(zip(z["molecule_id"], z["logit"].astype(np.float32)))
width = np.load(f"{P10}/fp_morgan2.npy", mmap_mode="r").shape[1] * 8
os.makedirs(f"{P10}/fp/{name}", exist_ok=True)
for s in ("A", "C"):
    pf = np.load(f"{W}/fp/fr_base_e8/pred_{s}.npz", allow_pickle=False)
    mass = dict(zip(pf["mol"], pf["mass"]))
    a = ans[ans.set.str[0] == s]
    mol = np.array([f"{s}_{k}" for k in a.ik14c], dtype=str)
    L = np.zeros((len(a), width), np.float32)
    for i, m in enumerate(a.molecule_id):
        L[i, : len(lg[m])] = lg[m]
    np.savez(
        f"{P10}/fp/{name}/pred_{s}.npz",
        mol=mol,
        key=np.asarray(a.ik14c.tolist(), dtype=str),
        mass=np.array([mass[m] for m in mol]),
        prob=np.zeros((len(a), 1), np.float16),
        logit=L,
    )
    print(s, len(a))
