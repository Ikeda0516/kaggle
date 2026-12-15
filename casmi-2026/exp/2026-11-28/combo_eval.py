#!/usr/bin/env python3
"""11-28 H-COMBO-POST (PLAN.md): on each CV set, the 0.505 chain's list -> H-STACK (the submitted cell, weights unchanged; v3check's
staging) -> the contrastive re-rank (tools/contrast.py, keep mode, lam 0.25), and the contrastive re-rank on the chain alone.
Scored against the answers, paired per molecule (bootstrap SE). Main CV = np3, np2b2f, nk2f, b1n (out of sample for every part);
cv2a/cv2b lf3 are recorded (the stack weights were fitted on those molecules).
usage: combo_eval.py TAG MODEL_DIR[,MODEL_DIR...] [SETS]   -> oof/combo_<TAG>.parquet and COMBO lines"""

import os, shutil, sys, tempfile
import numpy as np, pandas as pd

R = "/mnt/c/Users/xlq/large/kg/casmi"
sys.path[:0] = [f"{R}/tools", f"{R}/exp/2026-11-27", f"{R}/exp/2026-11-28"]
import contrast as CT, v3check as V3, ct_eval as CE

C = V3.C
Q = CE.Q
SETS = {
    "np3": ("505", "np3"),
    "np2b2f": ("505", "np2b2f"),
    "nk2f": ("505", "nk2f"),
    "b1n": ("505", "b1n"),
    "cv2a": ("505lf3", "cv2a"),
    "cv2b": ("505lf3", "cv2b"),
}
MAIN = ("np3", "np2b2f", "nk2f", "b1n")


def stacked(S, TAG):
    """the H-STACK cell applied to the chain's files -> its submission frame (the chain's own if the cell skipped itself)"""
    W = tempfile.mkdtemp(
        prefix=f"combo_{S}_", dir=os.environ.get("TMPDIR", "/tmp")
    )
    try:
        V3.stage(W, S, TAG, "stack")
        ok = V3.run_post(W, "stack")
        s = pd.read_csv(f"{W}/submission.csv")
        if not ok:
            print(f"COMBO {S}: the stack cell skipped itself", flush=True)
        return s
    finally:
        shutil.rmtree(W, ignore_errors=True)


def main():
    tag = sys.argv[1]
    mds = sys.argv[2].split(",")
    sets = sys.argv[3].split(",") if len(sys.argv) > 3 else list(SETS)
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = [CT.load(m, device=dev) for m in mds]
    model = models if len(models) > 1 else models[0]
    rng = np.random.default_rng(0)
    rows = []
    for S in sets:
        tg, ss = SETS[S]
        A = "np2b2" if ss.startswith("np2b2") else ss
        sub = pd.read_csv(f"{C}/sub_{tg}_{ss}.csv")
        sub.columns = ["molecule_id", "smiles"] + list(sub.columns[2:])
        sub["molecule_id"] = sub.molecule_id.astype(str)
        ours = pd.read_parquet(
            f"{C}/ev/w{tg}_{ss}/neural_ours.parquet",
            columns=["molecule_id", "smiles", "metric_key"],
        )
        CE._K.update(
            {
                a: b
                for a, b in zip(ours.smiles, ours.metric_key)
                if isinstance(b, str) and len(b) == 14
            }
        )
        q = pd.read_parquet(f"{Q}/{ss}_test.parquet")
        a = pd.read_parquet(f"{C}/ans_{A}.parquet")
        a["molecule_id"] = a.molecule_id.astype(str)
        ans = dict(zip(a.molecule_id, a.ik14c))
        grp = dict(zip(a.molecule_id, a.set))
        st = stacked(ss, tg)
        st.columns = ["molecule_id", "smiles"] + list(st.columns[2:])
        st["molecule_id"] = st.molecule_id.astype(str)
        subs = {
            "chain": sub[["molecule_id", "smiles"]],
            "stack": st[["molecule_id", "smiles"]],
        }
        subs["ct"] = CT.apply(
            subs["chain"], ours, q, model, lam=CT.LAM, device=dev, mode="keep"
        )
        subs["stack_ct"] = CT.apply(
            subs["stack"], ours, q, model, lam=CT.LAM, device=dev, mode="keep"
        )
        t = pd.DataFrame(
            {f"rr_{k}": CE.rr(v, ans) for k, v in subs.items()}
        ).fillna(0.0)
        t["molecule_id"] = t.index
        t["set"] = t.molecule_id.map(grp)
        t["cv"] = S
        rows.append(t.reset_index(drop=True))
        for k in ("stack", "ct", "stack_ct"):
            d = t[f"rr_{k}"] - t.rr_chain
            m, se = CE.bs(d, rng)
            print(
                f"COMBO {tag} {S:6s} {k:8s} n {len(t)} chain {t.rr_chain.mean():.4f} new {t[f'rr_{k}'].mean():.4f} d {m:+.4f} se {se:.4f} up {(d > 0).sum()} dn {(d < 0).sum()}",
                flush=True,
            )
        d = t.rr_stack_ct - t.rr_stack
        print(
            f"COMBO {tag} {S:6s} stack_ct-stack d %+.4f se %.4f"
            % CE.bs(d, rng),
            flush=True,
        )
    T = pd.concat(rows, ignore_index=True)
    T.to_parquet(f"{R}/oof/combo_{tag}.parquet", index=False)
    M = T[T.cv.isin(MAIN)]
    if len(M):
        for k in ("stack", "ct", "stack_ct"):
            d = M[f"rr_{k}"] - M.rr_chain
            print(
                f"COMBO {tag} MAIN {k:8s} n {len(M)} d %+.4f se %.4f"
                % CE.bs(d, rng)
            )
        d = M.rr_stack_ct - M.rr_stack
        print(
            f"COMBO {tag} MAIN stack_ct-stack d %+.4f se %.4f" % CE.bs(d, rng)
        )


if __name__ == "__main__":
    main()
