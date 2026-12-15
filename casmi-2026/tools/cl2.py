#!/usr/bin/env python3
"""Trust CV v2 scores of a contrastive model (11-16): tools/clmodel.py ranks over the train structures only (v1); this scores a saved
model.pt against the v2 candidate DB (tools/cv2.py: train + the public pool, 710k structures; C's structures added for C) with the same
window rule, and writes oof/cv2_<tag>_<set>_S2.parquet (mol, rr_wide, rr_narrow, n_cand) for `tools/cv2.py judge`, plus the candidate
scores work/fp/<tag>/cand2_<set>.npz (off, row, score: rows of the v2 DB) for fusions.
  cl2.py --tag T        (needs a GPU only for speed; Morgan radius 2 models only: the v2 DB has that fingerprint)
Tests: tests/test_cv2.py."""

import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F, clmodel as C, cv2 as V

D = F.D


def score(tag, work=None, window=None):
    import torch

    work = work or D
    out = f"{work}/fp/{tag}"
    ck = torch.load(f"{out}/model.pt", map_location="cpu", weights_only=False)
    g = ck["args"]
    assert g.get("fp", "morgan2") == "morgan2", (
        "the v2 DB holds Morgan radius 2 fingerprints only"
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = F.Data(work=work, fp="morgan2", all_structs=g.get("all", False))
    model = C.build(
        g["d"], g["layers"], g["heads"], g["emb"], data.FP.shape[1] * 8
    ).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    amp = (
        dict(device_type="cuda", dtype=torch.bfloat16)
        if dev == "cuda"
        else dict(device_type="cpu", enabled=False)
    )
    T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=dev)
    res = {}
    E0 = None
    for name in ("A", "B", "C"):
        if name == "C" and not os.path.exists(f"{work}/cv/queries_C.npz"):
            continue
        db = V.load_db(work, with_c=name == "C")
        if E0 is None:
            E0 = C.embed_structs(model, V.load_db(work)["fp"], dev, amp)
        E = (
            E0
            if name != "C"
            else np.concatenate(
                [E0, C.embed_structs(model, db["fp"][len(E0) :], dev, amp)]
            )
        )
        o = np.argsort(db["mass"], kind="stable")
        ms = db["mass"][o]
        x, mol, key, M, ok = C.query_arrays(data, name, work)
        Z = np.full((len(M), E.shape[1]), np.nan, np.float32)
        with torch.no_grad():
            idx = np.where(ok)[0]
            for i in range(0, len(idx), 512):
                ii = idx[i : i + 512]
                xb = (
                    T(x[0][ii]),
                    T(x[1][ii]),
                    T(x[2][ii]),
                    T(x[3][ii].astype(np.int64), torch.long),
                    T(x[4][ii].astype(np.int64), torch.long),
                    T(x[5][ii].astype(np.int64), torch.long),
                    T(x[6][ii]),
                )
                with torch.autocast(**amp):
                    Z[ii] = model.spectra(*xb).cpu().numpy()
        rows = []
        off = [0]
        crow = []
        csc = []
        for m in np.unique(mol):
            sel = mol == m
            k = key[sel][0]
            good = sel & ok
            if not good.any():
                rows.append((m, 0.0, 0.0, 0))
                off.append(off[-1])
                continue
            Mm = float(np.nanmedian(M[good]))
            q = Z[good].mean(0)
            q /= max(np.linalg.norm(q), 1e-9)
            tol = max(Mm * 1e-5, 0.003)
            a, b = np.searchsorted(ms, [Mm - tol, Mm + tol])
            c = o[a:b]
            if len(c) == 0:
                rows.append((m, 0.0, 0.0, 0))
                off.append(off[-1])
                continue
            s = (E[c] @ q).astype(np.float64)
            ppm = (db["mass"][c] - Mm) / Mm * 1e6
            rr = []
            for w in (None, window):
                h = np.where(db["key"][c[V.order(s, ppm, w)]][:25] == k)[0]
                rr.append(1.0 / (h[0] + 1) if len(h) else 0.0)
            rows.append((m, rr[0], rr[1], len(c)))
            crow.append(c)
            csc.append(s.astype(np.float32))
            off.append(off[-1] + len(c))
        df = pd.DataFrame(
            rows, columns=["mol", "rr_wide", "rr_narrow", "n_cand"]
        )
        os.makedirs("oof", exist_ok=True)
        df.to_parquet(f"oof/cv2_{tag}_{name}_S2.parquet", index=False)
        np.savez(
            f"{out}/cand2_{name}.npz",
            mol=np.unique(mol).astype(str),
            off=np.array(off, np.int64),
            row=np.concatenate(crow).astype(np.int32)
            if crow
            else np.zeros(0, np.int32),
            score=np.concatenate(csc) if csc else np.zeros(0, np.float32),
        )
        res[name] = dict(
            mrr_wide=float(df.rr_wide.mean()),
            mrr_narrow=float(df.rr_narrow.mean()),
            hit1=float((df.rr_narrow == 1).mean()),
            n=len(df),
            n_cand=float(df.n_cand.median()),
        )
        print(
            f"{tag} v2 {name}: MRR {df.rr_narrow.mean():.4f} (10 ppm only {df.rr_wide.mean():.4f}) hit@1 {(df.rr_narrow == 1).mean():.3f} candidates {df.n_cand.median():.0f}",
            flush=True,
        )
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    win = json.load(open("oof/tims_window.json"))
    r = score(a.tag, window=(win["b"], win["W"]))
    p = f"{D}/fp/{a.tag}/result.json"
    j = json.load(open(p)) if os.path.exists(p) else {}
    j["v2"] = r
    json.dump(j, open(p, "w"), indent=1)
