#!/usr/bin/env python3
"""The PUBLIC FPNet's logits for the spectra of a competition-format test.parquet (11-16, H-PUBCMP in PLAN.md). Runs INSIDE tools/dbox.sh's
box (code and weights are the public pipeline's: casmi26-v3-models/code/casmi, fold-safe checkpoints). Per molecule and ionization mode
ONE input = the merge of up to 8 spectra (casmi.spectra.merge_spectra + fpnet.prep_peaks, as the public evaluation does); the molecule's
logits = the mean over its modes. Checkpoints are averaged (logits) when several are given.
  pub_fpnet_pred.py --test /kaggle/input/comp/test.parquet --ckpt A.pt[,B.pt...] --out OUT.npz
  OUT.npz: molecule_id (str), n_spec, logit float16 [n, nbits], and the per-mode rows (pm_mol, pm_mode, pm_logit).
Tests: none here (needs the public code; the numbers are checked against the public evaluation in EXP)."""

import argparse, sys, numpy as np

CODE = "/kaggle/input/v4g/casmi26-v3-models/code"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, CODE)
    import pandas as pd, torch
    from casmi import fpnet, chem
    from casmi.spectra import merge_spectra

    t = pd.read_parquet(a.test)
    models = [fpnet.load_model(p, "cuda") for p in a.ckpt.split(",")]
    dtype = fpnet.autocast_dtype("cuda")
    items = []
    own = []
    for (m, md), g in t.groupby(["molecule_id", "ionization_mode"], sort=True):
        g = g.iloc[:8]
        r0 = g.iloc[0]
        ces = [
            float(np.mean(c))
            for c in g.collision_energy_ev
            if c is not None and len(c)
        ]
        if len(g) == 1:
            mz, it = (
                np.asarray(r0.ms2_mzs, np.float64),
                np.asarray(r0.ms2_normalized_intensities, np.float64),
            )
        else:
            mz, it = merge_spectra(
                [
                    (np.asarray(x, np.float64), np.asarray(y, np.float64))
                    for x, y in zip(g.ms2_mzs, g.ms2_normalized_intensities)
                ]
            )
        pm, pi = fpnet.prep_peaks(mz, it, float(r0.precursor_mz))
        nm = int(
            sum(
                max(1, len(c) if c is not None else 0)
                for c in g.collision_energy_ev
            )
        )
        items.append(
            dict(
                mz=pm,
                it=pi,
                prec=float(r0.precursor_mz),
                adduct_ix=int(chem.adduct_index(r0.adduct)),
                ce=float(np.mean(ces)) if ces else 0.0,
                ce_known=1.0 if ces else 0.0,
                n_merged=min(nm, 8),
                mode=1.0 if md == "positive" else -1.0,
            )
        )
        own.append((m, md))
    Z = []
    with torch.no_grad():
        for s in range(0, len(items), 128):
            inp = fpnet.collate(items[s : s + 128], "cuda")
            with torch.autocast("cuda", dtype=dtype):
                Z.append(
                    torch.stack([mm(*inp)[0].float() for mm in models])
                    .mean(0)
                    .cpu()
                    .numpy()
                )
    Z = np.concatenate(Z)
    mols = sorted(set(m for m, _ in own))
    ix = {m: i for i, m in enumerate(mols)}
    L = np.zeros((len(mols), Z.shape[1]), np.float32)
    n = np.zeros(len(mols))
    for (m, _), z in zip(own, Z):
        L[ix[m]] += z
        n[ix[m]] += 1
    L /= n[:, None]
    ns = t.groupby("molecule_id").size().reindex(mols).values
    np.savez(
        a.out,
        molecule_id=np.array(mols, dtype=str),
        n_spec=ns,
        logit=L.astype(np.float16),
        pm_mol=np.array([m for m, _ in own], dtype=str),
        pm_mode=np.array([md for _, md in own], dtype=str),
        pm_logit=Z.astype(np.float16),
    )
    print(
        "PUB_PRED_DONE",
        a.out,
        len(mols),
        "molecules,",
        len(items),
        "inputs, nbits",
        Z.shape[1],
        "models",
        len(models),
        flush=True,
    )


if __name__ == "__main__":
    main()
