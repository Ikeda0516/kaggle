#!/usr/bin/env python3
"""11-19 H-NP2b (PLAN.md): natural-product query sets that no public model has seen, for the chain CV and for our own pipeline.

Source: the MassBank library the chain mounts (samartalwar/casmi-2026-spectral-library-massbankharmonized, spectra.parquet). Kept: MS2
spectra with a test adduct (tools/fpmodel.ADDUCT_LIST) and at least 3 peaks, whose structure (metric key, tools/metric.ik14) is NOT in
train.parquet and IS a natural product (plain InChIKey-14 in COCONUT (extlib coconut_index) or LOTUS (knowledge table)); at most 5 spectra
per structure (seed 0). Set N2 = the structure is in the chain's PubChem tier (pc_ik14), N3 = it is not.
The instrument is written as timsTOF (as every hidden-test row), the m/z of positive spectra lowered by 0.000548 (tools/cvtest.corrected).
The structures must then be removed from the chain's MassBank and extlib copies (np2_filter.py --sets N2 N3).

Outputs:
  $B/in/np2b_comp/{test.parquet, sample_submission.csv, train.parquet (hard link of comp_full's)}
  ~/kg/casmi/work/chain/ans_np2b.parquet (molecule_id, set, ik14c, smiles)
  ~/kg/casmi/work_np2b/cv/{queries_C.npz, structs_C.parquet}   (set C of a separate work dir: tools/pcrank.py and flare.py genrank run unchanged)
Run on DL-BoxII: PYTHONPATH=~/casmi/pylib ~/ntl/.venv/bin/python exp/2026-11-19/build_np2b.py"""

import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.expanduser("~/casmi/tools"))
import metric as M, specs as S, fpmodel as F, cvtest as T
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
B = "/var/tmp/casmi_base"
IN = f"{B}/in"
K = os.path.expanduser("~/kg/casmi")
W = f"{K}/work_np2b"
MB = f"{IN}/samartalwar__casmi-2026-spectral-library-massbankharmonized/spectra.parquet"


def main():
    mb = pd.read_parquet(
        MB,
        columns=[
            "spectrum_id",
            "smiles",
            "inchikey",
            "precursor_mz",
            "adduct",
            "ion_mode",
            "ms_type",
            "collision_energy",
            "mzs",
            "intensities",
        ],
    )
    mb = mb[
        (mb.ms_type == "MS2")
        & mb.adduct.isin(F.ADDUCT_LIST)
        & (mb.mzs.map(lambda v: 0 if v is None else len(v)) >= 3)
    ].copy()
    us = mb.smiles.dropna().unique()
    keys = {s: M.ik14(s) for s in us}
    mb["ik14c"] = mb.smiles.map(keys)
    mb["pk"] = mb.inchikey.astype(str).str[:14]
    train_keys = set(
        pd.read_parquet(
            f"{K}/work_p10k/structs.parquet", columns=["ik14c"]
        ).ik14c.astype(str)
    )
    np_keys = set(
        pd.read_parquet(
            f"{IN}/takumuhata__casmi26-extlib/coconut_index.parquet",
            columns=["inchikey14"],
        ).inchikey14.astype(str)
    )
    np_keys |= set(
        pd.read_parquet(
            f"{IN}/dmitriigluzdov__casmi26-natural-product-knowledge-table/natural_products.parquet",
            columns=["ik14"],
        ).ik14.astype(str)
    )
    ok = mb.ik14c.notna() & ~mb.ik14c.isin(train_keys) & mb.pk.isin(np_keys)
    sel = mb[ok]
    print(
        f"MassBank MS2 with a test adduct: {len(mb)} spectra; natural products not in train: {sel.ik14c.nunique()} structures, {len(sel)} spectra"
    )
    rng = np.random.default_rng(0)
    rows = []
    for k, g in sel.groupby("ik14c", sort=True):
        r = np.sort(g.index.values)
        rows += list(
            np.sort(rng.choice(r, 5, replace=False)) if len(r) > 5 else r
        )
    sub = sel.loc[sorted(rows)]
    pc = np.load(
        f"{IN}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    ukeys = sub.drop_duplicates("ik14c")[
        ["ik14c", "pk", "smiles"]
    ].reset_index(drop=True)
    ukeys["in_pc"] = np.isin(
        np.array(ukeys.pk.tolist(), dtype="S14"), np.asarray(pc)
    )
    ukeys["set"] = np.where(ukeys.in_pc, "N2", "N3")
    ids = T.mol_ids(ukeys.ik14c.tolist(), salt="np2b")
    print(
        ukeys.set.value_counts().to_dict(), "structures;", len(sub), "spectra"
    )
    # the chain's competition directory
    out = f"{IN}/np2b_comp"
    os.makedirs(out, exist_ok=True)
    trows = []
    for r, x in sub.iterrows():
        pos = str(x.ion_mode).upper().startswith("POS")
        it = np.array([float(v) for v in x.intensities], np.float64)
        bp = float(it.max()) if len(it) else 0.0
        mz, pr = T.corrected(x.mzs, x.precursor_mz, pos)
        co, ce = T._ce(x.collision_energy)
        trows.append(
            (
                ids[x.ik14c],
                T.spec_id(f"mb:{x.spectrum_id}"),
                mz,
                [float(v) for v in (it / bp if bp > 0 else it)],
                bp,
                x.adduct,
                "positive" if pos else "negative",
                "timsTOF",
                pr,
                co,
                ce,
                "eV" if co is not None and ce else None,
            )
        )
    n = T.write_test(T._frame(trows), out)
    if os.path.exists(f"{out}/train.parquet"):
        os.unlink(f"{out}/train.parquet")
    os.link(f"{IN}/comp_full/train.parquet", f"{out}/train.parquet")
    ans = pd.DataFrame(
        {
            "molecule_id": [ids[k] for k in ukeys.ik14c],
            "set": ukeys.set,
            "ik14c": ukeys.ik14c,
            "smiles": ukeys.smiles,
        }
    )
    ans.to_parquet(f"{K}/work/chain/ans_np2b.parquet", index=False)
    print("chain CV:", n, "molecules ->", out)
    # our own pipeline: set C of a separate work directory
    os.makedirs(f"{W}/cv", exist_ok=True)
    N = len(sub)
    MZ = np.zeros((N, 64), np.float32)
    IT = np.zeros((N, 64), np.float32)
    for i, (_, x) in enumerate(sub.iterrows()):
        m, w = S.top_peaks(
            [float(v) for v in x.mzs],
            [float(v) for v in x.intensities],
            float(x.precursor_mz),
            64,
        )
        MZ[i, : len(m)] = m
        IT[i, : len(w)] = w
    ce = np.array(
        [
            np.mean(T._ce(c)[1]) if T._ce(c)[1] else np.nan
            for c in sub.collision_energy
        ],
        np.float32,
    )
    np.savez(
        f"{W}/cv/queries_C.npz",
        mz=MZ,
        it=IT,
        prec=sub.precursor_mz.astype(np.float32).values,
        ce=ce,
        adduct=F.adduct_ids(sub.adduct),
        mode=(
            ~sub.ion_mode.astype(str).str.upper().str.startswith("POS")
        ).values.astype(np.int8),
        mol=np.array(["C_" + k for k in sub.ik14c], dtype=str),
        ik14c=np.array(list(sub.ik14c), dtype=str),
    )
    st = ukeys[["ik14c", "smiles"]].copy()
    st["mass"] = [ExactMolWt(Chem.MolFromSmiles(s)) for s in st.smiles]
    st.to_parquet(f"{W}/cv/structs_C.parquet", index=False)
    print("own pipeline:", N, "spectra ->", W)


if __name__ == "__main__":
    main()
