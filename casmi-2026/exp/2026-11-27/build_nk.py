#!/usr/bin/env python3
"""11-27 Trust CV v3 (3) H-NK (PLAN.md): a chain-CV set whose answers are NOT in any natural-product table (every NP answer of cv2/np2b/np3
is in the casmi-np-keys table by construction, which hides the cost of table-based moves such as H-NPBLOCK). Built exactly as
exp/2026-11-25/build_np3.py (GNPS-full + extlib spectra, not in train or an earlier CV set, test adducts, >= 3 peaks, 157-1159 Da, salts ->
parent, clean_np3 checks), except: the structure must be in NONE of COCONUT (extlib coconut_index), the NP knowledge table and
casmi-np-keys; MULTIPLEX spectra are dropped; only RDKit NP_Score >= 0 (natural-product-like) structures are kept. K2 = in the chain's
PubChem stage, K3 = not. Copies of the chain's MassBank and GNPS-full/extlib without these structures: $B/in/<dataset>_nk.
Outputs: $B/in/nk_comp/{test.parquet, sample_submission.csv, train.parquet}, ~/kg/casmi/work/chain/ans_nk.parquet (column npscore).
Run on DL-BoxII: PYTHONPATH=~/casmi/pylib:~/casmi/exp/2026-11-19 ~/ntl/.venv/bin/python exp/2026-11-27/build_nk.py
11-28 H-NK2: NK_TAG=nk2 NK_PUBCHEM=1 builds the stratum whose answers ARE in the chain's PubChem stage (pc_ik14, 106 M keys) but in no NP
table (nk came out 489/500 outside PubChem: class-3-like); outputs nk2_comp, ans_nk2, <dataset>_nk2."""

import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.expanduser("~/casmi/tools"))
sys.path.insert(0, os.path.expanduser("~/casmi/exp/2026-11-19"))
import metric as M, fpmodel as F, cvtest as T

sys.path.insert(0, os.path.expanduser("~/casmi/exp/2026-11-25"))
import clean_np3 as CL
from np2_filter import link_copy, replace

B = "/var/tmp/casmi_base"
IN = f"{B}/in"
K = os.path.expanduser("~/kg/casmi")
N_TARGET = 500
MAXSP = 5
MULTI = 0.30
TAG = os.environ.get("NK_TAG", "nk")
assert TAG in ("nk", "nk2")
NEED_PC = os.environ.get("NK_PUBCHEM") == "1"
SRC = {
    "gn": "taeyangg4__casmi26-extlib-gnps-full",
    "ex": "takumuhata__casmi26-extlib",
}
MB = "samartalwar__casmi-2026-spectral-library-massbankharmonized"


def parent(s):
    """11-25: the largest organic fragment, uncharged where possible -> (smiles, exact mass; NaN mass if still charged)"""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Descriptors import ExactMolWt

    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return (None, np.nan)
    m = rdMolStandardize.Uncharger().uncharge(
        rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(m)
    )
    return (
        Chem.MolToSmiles(m),
        ExactMolWt(m) if Chem.GetFormalCharge(m) == 0 else np.nan,
    )


def main():
    train = set(
        pd.read_parquet(
            f"{IN}/comp_full/train.parquet", columns=["inchikey14"]
        ).inchikey14.astype(str)
    )
    cv = set()
    for a in ("cv2a", "cv2b", "np2b", "np2b2", "np3") + (
        ("nk",) if TAG == "nk2" else ()
    ):
        cv |= set(
            pd.read_parquet(f"{K}/work/chain/ans_{a}.parquet").ik14c.astype(
                str
            )
        )
    npk = set(
        pd.read_parquet(
            f"{IN}/{SRC['ex']}/coconut_index.parquet", columns=["inchikey14"]
        ).inchikey14.astype(str)
    )
    npk |= set(
        pd.read_parquet(
            f"{IN}/dmitriigluzdov__casmi26-natural-product-knowledge-table/natural_products.parquet",
            columns=["ik14"],
        ).ik14.astype(str)
    )
    npk |= set(
        pd.read_parquet(f"{K}/work/npkeys/np_keys.parquet").k.astype(str)
    )  # the H-NPBLOCK table (plain keys)
    print("natural-product keys (any table):", len(npk))
    parts = []
    for tag, ds in SRC.items():
        m = pd.read_parquet(f"{IN}/{ds}/ext_meta.parquet")
        m["row"] = np.arange(len(m))
        m["src"] = tag
        m["pk"] = m.inchikey14.astype(str).str[:14]
        m = m[
            m.adduct.isin(F.ADDUCT_LIST)
            & ~m.pk.isin(npk)
            & ~m.pk.isin(train)
            & ~m.pk.isin(cv)
        ]
        parts.append(m)
    c = pd.concat(parts, ignore_index=True)
    # 11-28 (the 11-27 run crashed on an unparsable parent after 1.5 h): the cheap filters first (MULTIPLEX, parent mass 157-1159 Da,
    # NP_Score >= 0 on the parent), then a random pre-sample of 3,000 library structures, and only then the slow official keys
    from rdkit import Chem

    c["multi"] = (
        c.source_library.astype(str)
        .str.contains("MULTIPLEX", case=False)
        .fillna(False)
        if "source_library" in c
        else False
    )
    c = c[~c.multi]
    par = {
        s: parent(s) for s in c.normalized_smiles.dropna().unique()
    }  # 11-25 fix: salts -> the parent (largest fragment)
    c["orig_smiles"] = c.normalized_smiles
    c["normalized_smiles"] = c.normalized_smiles.map(
        lambda s: par.get(s, (None, None))[0]
    )
    c["mass"] = c.orig_smiles.map({s: m for s, (p, m) in par.items()})
    c = c[c.normalized_smiles.notna() & (c.mass >= 157) & (c.mass <= 1159)]

    def mol(p):
        try:
            return Chem.MolFromSmiles(p)
        except Exception:
            return None

    mols = {p: mol(p) for p in c.normalized_smiles.unique()}
    c = c[c.normalized_smiles.map(lambda p: mols.get(p) is not None)]
    from rdkit.Chem import RDConfig

    sys.path.insert(0, os.path.join(RDConfig.RDContribDir, "NP_Score"))
    import npscorer

    fsc = npscorer.readNPModel()
    nps = {}
    for p0 in c.normalized_smiles.unique():
        try:
            nps[p0] = npscorer.scoreMol(mols[p0], fsc)
        except Exception:
            nps[p0] = None
    c["npscore"] = c.normalized_smiles.map(nps)
    print(f"NP_Score >= 0: {int((c.npscore >= 0).sum())} of {len(c)} spectra")
    c = c[c.npscore >= 0]
    if NEED_PC:  # H-NK2: the answer must be in the chain's PubChem stage
        pcs = np.load(
            f"{IN}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        u0 = c.pk.unique()
        inpc = set(
            np.asarray(u0)[
                np.isin(np.array(u0.tolist(), dtype="S14"), np.asarray(pcs))
            ]
        )
        c = c[c.pk.isin(inpc)]
        print(
            f"in the PubChem stage: {len(inpc)} library structures, {len(c)} spectra"
        )
    rng0 = np.random.default_rng(1)
    pool = c.pk.unique()
    pool = set(rng0.choice(pool, min(3000, len(pool)), replace=False))
    c = c[c.pk.isin(pool)]
    print(f"pre-sample: {len(pool)} library structures, {len(c)} spectra")
    c["raw_ik14"] = c.orig_smiles.map(
        {s: M.ik14(s) for s in c.orig_smiles.unique()}
    )
    c["ppk"] = c.normalized_smiles.map(
        {
            p: Chem.MolToInchiKey(mols[p])[:14]
            for p in c.normalized_smiles.unique()
        }
    )  # plain key of the parent
    smi = {s: M.ik14(s) for s in c.normalized_smiles.dropna().unique()}
    c["ik14c"] = c.normalized_smiles.map(smi)
    c = c[
        c.ik14c.notna()
        & ~c.ik14c.isin(train)
        & ~c.ik14c.isin(cv)
        & ~c.ppk.isin(train)
        & ~c.ppk.isin(cv)
        & ~c.ppk.isin(npk)
        & ~c.ik14c.isin(npk)
    ]
    ok = [
        CL.ok_mass(m) and CL.ok_spectrum(float(p), a, md, m)
        for p, a, md, m in zip(
            c.precursor_mz, c.adduct, c.ionization_mode, c.mass
        )
    ]
    print(
        f"spectrum checks (precursor, polarity, mass fits the parent, 157-1159 Da): kept {sum(ok)} of {len(c)}"
    )
    c = c[np.array(ok, bool)]
    arr = {
        t: (
            np.load(f"{IN}/{ds}/ext_mz.npy", mmap_mode="r"),
            np.load(f"{IN}/{ds}/ext_in.npy", mmap_mode="r"),
        )
        for t, ds in SRC.items()
    }
    c["npk"] = [int((arr[t][0][r] > 0).sum()) for t, r in zip(c.src, c.row)]
    c = c[c.npk >= 3]
    c = c.drop_duplicates(
        ["ik14c", "adduct", "precursor_mz", "npk"]
    )  # the same spectrum in both libraries
    s = c.groupby("ik14c").agg(multi=("multi", "all")).reset_index()
    rng = np.random.default_rng(0)
    s = s.iloc[rng.permutation(len(s))]
    nm = int(N_TARGET * MULTI)
    pick = (
        pd.concat([s[~s.multi].head(N_TARGET), s[s.multi].head(nm)]).head(
            N_TARGET
        )
        if (~s.multi).sum() < N_TARGET
        else s[~s.multi].head(N_TARGET)
    )
    print(
        f"candidates: {s.ik14c.nunique()} structures ({int(s.multi.sum())} multiplex-only); picked {len(pick)} ({int(pick.multi.sum())} multiplex)"
    )
    sel = c[c.ik14c.isin(set(pick.ik14c))]
    rows = []
    for k, g in sel.groupby("ik14c", sort=True):
        ix = g.index.values
        rows += list(
            np.sort(rng.choice(ix, MAXSP, replace=False))
            if len(ix) > MAXSP
            else ix
        )
    sub = sel.loc[sorted(rows)]
    pc = np.load(
        f"{IN}/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    u = sub.drop_duplicates("ik14c")[
        ["ik14c", "ppk", "normalized_smiles", "multi", "npscore"]
    ].reset_index(drop=True)
    u["set"] = np.where(
        np.isin(np.array(u.ppk.tolist(), dtype="S14"), np.asarray(pc)),
        "K2",
        "K3",
    )
    ids = T.mol_ids(u.ik14c.tolist(), salt=TAG)
    print(
        u.set.value_counts().to_dict(),
        "structures;",
        len(sub),
        "spectra; by source",
        sub.src.value_counts().to_dict(),
    )
    print(
        "instruments:",
        sub.instrument_type.astype(str).value_counts().head(6).to_dict(),
    )
    out = f"{IN}/{TAG}_comp"
    os.makedirs(out, exist_ok=True)
    trows = []
    for _, x in sub.iterrows():
        mzs, its = arr[x.src][0][x.row], arr[x.src][1][x.row]
        keep = mzs > 0
        mzs, its = mzs[keep].astype(np.float64), its[keep].astype(np.float64)
        pos = str(x.ionization_mode).lower().startswith("pos")
        bp = float(its.max()) if len(its) else 0.0
        mz, pr = T.corrected(mzs, x.precursor_mz, pos)
        trows.append(
            (
                ids[x.ik14c],
                T.spec_id(f"{TAG}:{x.src}:{x.row}"),
                mz,
                [float(v) for v in (its / bp if bp > 0 else its)],
                bp,
                x.adduct,
                "positive" if pos else "negative",
                "timsTOF",
                pr,
                None,
                [],
                None,
            )
        )
    n = T.write_test(T._frame(trows), out)
    if os.path.exists(f"{out}/train.parquet"):
        os.unlink(f"{out}/train.parquet")
    os.link(f"{IN}/comp_full/train.parquet", f"{out}/train.parquet")
    ans = pd.DataFrame(
        {
            "molecule_id": [ids[k] for k in u.ik14c],
            "set": u.set,
            "ik14c": u.ik14c,
            "smiles": u.normalized_smiles,
            "multiplex": u.multi,
            "npscore": u.npscore,
        }
    )
    ans.to_parquet(f"{K}/work/chain/ans_{TAG}.parquet", index=False)
    print("chain CV:", n, "molecules ->", out)
    keys = (
        set(u.ik14c) | set(u.ppk) | set(sub.pk) | set(sub.raw_ik14.dropna())
    )  # copies of the chain's libraries without np3
    d = f"{IN}/{MB}_{TAG}"
    link_copy(f"{IN}/{MB}", d)
    for f in ("spectra.parquet", "structures_with_fingerprints.parquet"):
        t = pd.read_parquet(f"{d}/{f}")
        drop = t["inchikey"].astype(str).str[:14].isin(keys)
        replace(
            f"{d}/{f}",
            lambda p, t=t, drop=drop: t[~drop].to_parquet(p, index=False),
        )
        print(f"{MB}/{f}: dropped {int(drop.sum())} of {len(t)}")
    t = pd.read_csv(f"{d}/spectra_preview.csv", dtype=str)
    drop = t["inchikey"].astype(str).str[:14].isin(keys)
    replace(
        f"{d}/spectra_preview.csv", lambda p: t[~drop].to_csv(p, index=False)
    )
    for ds in SRC.values():
        d = f"{IN}/{ds}_{TAG}"
        link_copy(f"{IN}/{ds}", d)
        meta = pd.read_parquet(f"{d}/ext_meta.parquet")
        keep = ~meta.inchikey14.astype(str).str[:14].isin(keys).values
        for f in ("ext_mz.npy", "ext_in.npy"):
            a = np.load(f"{d}/{f}", allow_pickle=False)
            assert len(a) == len(meta), f
            replace(f"{d}/{f}", lambda p, a=a: np.save(p, a[keep]))
        replace(
            f"{d}/ext_meta.parquet",
            lambda p: meta[keep].to_parquet(p, index=False),
        )
        print(f"{ds}: dropped {int((~keep).sum())} of {len(meta)}")


if __name__ == "__main__":
    main()
