"""11-16 (H-CL in PLAN.md: "合わせ = 候補ごとの点を問い合わせの中で z にして足す、重み 1:1"), on the Trust CV v2 DB: a fingerprint model's
log-likelihood (work/fp/<fp>/pred_*.npz) and a contrastive model's cosine (work/fp/<cl>/cand2_*.npz of tools/cl2.py) over the same
candidates -> oof/cv2_fuse_<fp>__<cl>_<set>_S2.parquet (mol, rr_wide, rr_narrow, n_cand) for `tools/cv2.py judge fuse_<fp>__<cl> --vs <fp>`.
Run: tools/dock.sh run python exp/2026-11-16/fuse_v2.py FP_TAG CL_TAG [W]"""

import json, sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import fpmodel as F, cv2 as V, clmodel as C

D = "/home/yuma/kg/casmi/work"
fp, cl = sys.argv[1], sys.argv[2]
w = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
win = json.load(open("oof/tims_window.json"))
win = (win["b"], win["W"])
name_out = f"fuse_{fp}__{cl}" + ("" if w == 1.0 else f"_w{w:g}")
for name in ("A", "B", "C"):
    db = V.load_db(D, with_c=name == "C")
    o = np.argsort(db["mass"], kind="stable")
    ms = db["mass"][o]
    z = np.load(f"{D}/fp/{fp}/pred_{name}.npz", allow_pickle=False)
    c2 = np.load(f"{D}/fp/{cl}/cand2_{name}.npz", allow_pickle=False)
    ci = {m: i for i, m in enumerate(c2["mol"])}
    rows = []
    for m, k, M, p in zip(z["mol"], z["key"], z["mass"], z["prob"]):
        i = ci.get(m)
        if i is None or not np.isfinite(M) or c2["off"][i + 1] == c2["off"][i]:
            rows.append((m, 0.0, 0.0, 0))
            continue
        c = c2["row"][c2["off"][i] : c2["off"][i + 1]]
        s_cl = c2["score"][c2["off"][i] : c2["off"][i + 1]]
        s_fp = F.loglik_scores(
            p, np.unpackbits(db["fp"][c], axis=1).astype(np.float32)
        )
        s = C.zfuse([s_fp, s_cl], [1.0, w])
        ppm = (db["mass"][c] - M) / M * 1e6
        rr = []
        for ww in (None, win):
            h = np.where(db["key"][c[V.order(s, ppm, ww)]][:25] == k)[0]
            rr.append(1.0 / (h[0] + 1) if len(h) else 0.0)
        rows.append((m, rr[0], rr[1], len(c)))
    df = pd.DataFrame(rows, columns=["mol", "rr_wide", "rr_narrow", "n_cand"])
    df.to_parquet(f"oof/cv2_{name_out}_{name}_S2.parquet", index=False)
    print(f"{name_out} {name}: MRR {df.rr_narrow.mean():.4f}")
