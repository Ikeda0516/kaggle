"""12-08 H-EXTLIB (PLAN.md): build "Source D", the declared extra libraries' spectra of structures the chain cannot already find.

usage (DL-BoxII): python -I exp/2026-12-08/extlib_d.py OUT_DIR
Keeps a spectrum when its structure (the library's InChIKey14) is in none of train.parquet, MassBank harmonized and GNPS-full (the
chain's Sources A and B), its library is not NIST-derived (host rule 750330), it has a SMILES RDKit reads, a precursor m/z in
[100, 1300], an ion mode, and at least 3 peaks with m/z > 0 and intensity > 0. The Enveda-180 leftovers are left out: the chain demotes
that synthetic library (Stage 8d). Writes OUT_DIR/extd_meta.parquet (smiles, inchikey14, precursor_mz, ionization_mode, adduct,
source, library), extd_offsets.npy (int64, len + 1), extd_mz.npy and extd_in.npy (float32, flat), and extd_report.json.
Tests: tests/test_extlib_d.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

IN = Path("/var/tmp/casmi_base/in")
FRAG = IN / "arsen123__casmi26-fraghub-novel-refs"
ZEN = IN / "yehudaitkin__casmi-zenodo-top128-novel-spectra/novel.parquet"
OPEN = IN / "sergiomalv__casmi-open-msms-spectra/public_spectra.parquet"
CC0 = IN / "aryanawasthiteykik__casmi26-gnps-community-cc0/gnps_cc0_trainschema.parquet"
PREC_LO, PREC_HI, MIN_PEAKS = 100.0, 1300.0, 3


def mode_of(v):
    """Return 'positive', 'negative' or '' from an ion-mode or adduct string."""
    s = str(v or "").strip().lower()
    if s.startswith("pos") or s in ("p", "+") or (s.endswith("+") and "]" in s):
        return "positive"
    if s.startswith("neg") or s in ("n", "-") or (s.endswith("-") and "]" in s):
        return "negative"
    return ""


def clean_peaks(mz, it):
    """Return (mz, it) as float32 with non-positive peaks dropped, sorted by m/z."""
    mz = np.asarray(mz if mz is not None else [], dtype=np.float64)
    it = np.asarray(it if it is not None else [], dtype=np.float64)
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[ok], it[ok]
    o = np.argsort(mz, kind="stable")
    return mz[o].astype(np.float32), it[o].astype(np.float32)


def keep_rows(df, searched, valid_smiles):
    """Return the boolean mask of the rows to keep (df has inchikey14, smiles, precursor_mz, ionization_mode, library)."""
    k = df.inchikey14.fillna("").astype(str)
    lib = df.library.fillna("").astype(str)
    prec = pd.to_numeric(df.precursor_mz, errors="coerce")
    return ((k.str.len() == 14) & ~k.isin(searched) & ~lib.str.contains("nist", case=False)
            & df.smiles.fillna("").astype(str).map(valid_smiles) & prec.between(PREC_LO, PREC_HI)
            & (df.ionization_mode != ""))


def frames():
    """Yield (name, meta DataFrame, peaks getter) for each library, with the common column names."""
    m = pd.read_parquet(FRAG / "meta.parquet")
    z = np.load(FRAG / "peaks.npz", allow_pickle=False)
    off, fmz, fit = z["offsets"], z["flat_mz"], z["flat_it"]
    meta = pd.DataFrame(dict(inchikey14=m.inchikey14, smiles=m.smiles, precursor_mz=m.precursor_mz,
                             ionization_mode=m.ionmode.map(mode_of), adduct="", library=m.source))
    yield "fraghub_novel", meta, lambda i: (fmz[off[i]:off[i + 1]], fit[off[i]:off[i + 1]])
    t = pd.read_parquet(ZEN)
    meta = pd.DataFrame(dict(inchikey14=t.inchikey14, smiles=t.smiles, precursor_mz=t.precursor_mz,
                             ionization_mode=t.adduct.map(mode_of), adduct=t.adduct, library=t.source))
    yield "zenodo_top128", meta, lambda i, t=t: (t.mzs.iat[i], t.intensities.iat[i])
    for name, path, smi in (("open_msms", OPEN, "smiles"), ("gnps_cc0", CC0, "normalized_smiles")):
        t = pd.read_parquet(path)
        meta = pd.DataFrame(dict(inchikey14=t.inchikey14, smiles=t[smi], precursor_mz=t.precursor_mz,
                                 ionization_mode=t.ionization_mode.map(mode_of), adduct=t.adduct, library=t.library))
        yield name, meta, lambda i, t=t: (t.ms2_mzs.iat[i], t.ms2_normalized_intensities.iat[i])


def searched_keys():
    """Return the InChIKey14 set of train, MassBank harmonized and GNPS-full."""
    k = set(pq.read_table(IN / "comp_full/train.parquet", columns=["inchikey14"]).column(0).to_pylist())
    mb = pq.read_table(IN / "samartalwar__casmi-2026-spectral-library-massbankharmonized/spectra.parquet", columns=["inchikey"])
    k |= {x[:14] for x in mb.column(0).to_pylist() if x}
    k |= set(pq.read_table(IN / "taeyangg4__casmi26-extlib-gnps-full/ext_meta.parquet", columns=["inchikey14"]).column(0).to_pylist())
    return {x for x in k if x}


def main():
    """Build Source D."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    searched = searched_keys()
    memo = {}

    def valid(s):
        if s not in memo:
            memo[s] = bool(s) and Chem.MolFromSmiles(s) is not None
        return memo[s]

    metas, mzs, its, report = [], [], [], {}
    for name, meta, peaks in frames():
        pre = keep_rows(meta.assign(smiles=""), searched, lambda s: True)  # everything but the SMILES check, to read fewer SMILES
        idx = np.flatnonzero(pre.values)
        sm = meta.smiles.fillna("").astype(str).values
        idx = np.array([i for i in idx if valid(sm[i])], dtype=np.int64)
        kept = []
        for i in idx:
            mz, it = clean_peaks(*peaks(int(i)))
            if len(mz) >= MIN_PEAKS:
                kept.append(int(i))
                mzs.append(mz)
                its.append(it)
        sub = meta.iloc[kept].assign(source=name)
        metas.append(sub)
        report[name] = dict(rows=int(len(meta)), kept=int(len(sub)), structures=int(sub.inchikey14.nunique()))
        print(name, report[name], flush=True)
    meta = pd.concat(metas, ignore_index=True)
    meta["precursor_mz"] = meta.precursor_mz.astype(float)
    meta[["smiles", "inchikey14", "precursor_mz", "ionization_mode", "adduct", "source", "library"]].astype(
        {"adduct": str, "library": str}).to_parquet(out / "extd_meta.parquet", index=False)
    off = np.zeros(len(mzs) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(x) for x in mzs])
    np.save(out / "extd_offsets.npy", off)
    np.save(out / "extd_mz.npy", np.concatenate(mzs).astype(np.float32))
    np.save(out / "extd_in.npy", np.concatenate(its).astype(np.float32))
    report.update(spectra=int(len(meta)), structures=int(meta.inchikey14.nunique()), peaks=int(off[-1]), searched=len(searched))
    (out / "extd_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
