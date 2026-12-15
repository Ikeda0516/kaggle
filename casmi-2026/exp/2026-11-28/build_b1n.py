#!/usr/bin/env python3
"""11-28 Trust CV v3 (3c) H-B1N (PLAN.md): a chain-CV set of FINDABLE answers that are in NO natural-product table (class-1-like):
train structures outside casmi-np-keys / COCONUT / the NP knowledge table, with spectra in >= 2 non-Enveda libraries of train. For each
of 500 structures (seed 0) one library L is the query library: up to 5 of its spectra (test adducts, >= 3 peaks, parent mass 157-1159 Da)
become queries (instrument written as timsTOF, positive m/z lowered by 0.000548 as every CV set; collision energies kept), ALL rows of
(structure, L) leave the CV's train, the other libraries' rows stay (so the chain can find the structure by library matching, as in
class 1). The structure also leaves the chain's external libraries (MassBank, GNPS-full, extlib) so the query spectra cannot match
themselves there.
Outputs: $B/in/b1n_comp/{test.parquet, sample_submission.csv, train.parquet}, ~/kg/casmi/work/chain/ans_b1n.parquet (set B1), and
$B/in/<library>_b1n copies.   Run on DL-BoxII: PYTHONPATH=~/casmi/pylib:~/casmi/exp/2026-11-19:~/casmi/exp/2026-11-25 ~/ntl/.venv/bin/python exp/2026-11-28/build_b1n.py"""

import os, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, os.path.expanduser("~/casmi/tools"))
sys.path.insert(0, os.path.expanduser("~/casmi/exp/2026-11-19"))
sys.path.insert(0, os.path.expanduser("~/casmi/exp/2026-11-25"))
import metric as M, fpmodel as F, cvtest as T, clean_np3 as CL
from np2_filter import link_copy, replace
from build_np3 import parent

B = "/var/tmp/casmi_base"
IN = f"{B}/in"
K = os.path.expanduser("~/kg/casmi")
N = 500
MAXSP = 5
TAG = os.environ.get("B1N_TAG", "b1n")
SEED = int(
    os.environ.get("B1N_SEED", "0")
)  # 11-28: more sets of the same kind (b1n2: seed 1, b1n excluded)
MB = "samartalwar__casmi-2026-spectral-library-massbankharmonized"
SRC = {
    "gn": "taeyangg4__casmi26-extlib-gnps-full",
    "ex": "takumuhata__casmi26-extlib",
}


def main():
    rng = np.random.default_rng(SEED)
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
    )
    print("NP keys", len(npk))
    cv = set()
    import glob as _g  # 11-29: every CV set's answers (more b1n sets for the trip)

    for p in sorted(_g.glob(f"{K}/work/chain/ans_*.parquet")):
        if os.path.basename(p) != f"ans_{TAG}.parquet":
            cv |= set(pd.read_parquet(p).ik14c.astype(str))
    tf = pq.ParquetFile(f"{IN}/comp_full/train.parquet")
    meta = tf.read(
        columns=[
            "ingest_lib",
            "inchikey14",
            "normalized_smiles",
            "adduct",
            "num_peaks",
        ]
    ).to_pandas()
    meta["row"] = np.arange(len(meta))
    meta = meta[~meta.ingest_lib.str.startswith("enveda")]
    nl = meta.groupby("inchikey14").ingest_lib.nunique()
    multi = set(nl[nl >= 2].index) - npk - cv
    q = meta[
        meta.inchikey14.isin(multi)
        & meta.adduct.isin(F.ADDUCT_LIST)
        & (meta.num_peaks >= 3)
    ]
    print(
        "structures outside the NP tables with >= 2 libraries:",
        len(multi),
        "| with a test-adduct spectrum:",
        q.inchikey14.nunique(),
    )
    cand = q.inchikey14.unique()
    rng.shuffle(cand)
    pick, rows = [], []
    for k in cand:
        if len(pick) >= N:
            break
        g = q[q.inchikey14 == k]
        smi = g.normalized_smiles.iloc[0]
        ps, mass = parent(smi)
        if ps is None or not CL.ok_mass(mass):
            continue
        ik = M.ik14(ps)
        if ik is None or ik in npk or ik in cv:
            continue
        L = rng.choice(sorted(g.ingest_lib.unique()))
        gl = g[g.ingest_lib == L]
        r = gl.row.values
        r = (
            np.sort(rng.choice(r, MAXSP, replace=False))
            if len(r) > MAXSP
            else r
        )
        pick.append((k, L, ik, ps))
        rows += [(k, L, int(x)) for x in r]
    print("picked", len(pick), "structures,", len(rows), "query spectra")
    P = pd.DataFrame(pick, columns=["pk", "lib", "ik14c", "smiles"])
    R = pd.DataFrame(rows, columns=["pk", "lib", "row"])
    ids = T.mol_ids(P.ik14c.tolist(), salt=TAG)
    idk = dict(zip(P.pk, P.ik14c))
    want = set(R.row)
    cols = [
        "adduct",
        "ionization_mode",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_orig",
        "collision_energy_ev",
        "collision_energy_orig_units",
        "base_peak_intensity",
        "inchikey14",
    ]
    trows, off = [], 0
    for g in range(tf.num_row_groups):
        n = tf.metadata.row_group(g).num_rows
        loc = [x - off for x in sorted(want) if off <= x < off + n]
        if loc:
            d = tf.read_row_group(g, columns=cols).take(loc).to_pandas()
            d.index = [off + x for x in loc]
            for x, z in d.iterrows():
                mz, it = (
                    np.asarray(z.ms2_mzs, float),
                    np.asarray(z.ms2_normalized_intensities, float),
                )
                pos = str(z.ionization_mode).lower().startswith("pos")
                mzc, pr = T.corrected(mz, z.precursor_mz, pos)
                trows.append(
                    (
                        ids[idk[z.inchikey14]],
                        T.spec_id(f"{TAG}:train:{x}"),
                        mzc,
                        [float(v) for v in it],
                        z.base_peak_intensity,
                        z.adduct,
                        "positive" if pos else "negative",
                        "timsTOF",
                        pr,
                        z.collision_energy_orig,
                        list(z.collision_energy_ev)
                        if z.collision_energy_ev is not None
                        else [],
                        z.collision_energy_orig_units,
                    )
                )
        off += n
    out = f"{IN}/{TAG}_comp"
    os.makedirs(out, exist_ok=True)
    n = T.write_test(T._frame(trows), out)
    print("test spectra", len(trows), "molecules", n)
    drop = set(
        meta[
            meta.set_index(["inchikey14", "ingest_lib"]).index.isin(
                list(zip(P.pk, P.lib))
            )
        ].row
    )  # all rows of (structure, L)
    w = None
    off = 0
    for g in range(tf.num_row_groups):
        t = tf.read_row_group(g)
        n_ = t.num_rows
        keep = np.array([(off + i) not in drop for i in range(n_)])
        off += n_
        t = t.filter(pa.array(keep))
        if w is None:
            w = pq.ParquetWriter(f"{out}/train.parquet.tmp", t.schema)
        w.write_table(t)
    w.close()
    os.replace(f"{out}/train.parquet.tmp", f"{out}/train.parquet")
    print("train rows removed", len(drop))
    pd.DataFrame(
        {
            "molecule_id": [ids[k] for k in P.ik14c],
            "set": "B1",
            "ik14c": P.ik14c,
            "smiles": P.smiles,
            "query_lib": P.lib,
        }
    ).to_parquet(f"{K}/work/chain/ans_{TAG}.parquet", index=False)
    keys = set(P.ik14c) | set(P.pk)
    d = f"{IN}/{MB}_{TAG}"
    link_copy(f"{IN}/{MB}", d)
    for f in ("spectra.parquet", "structures_with_fingerprints.parquet"):
        t = pd.read_parquet(f"{d}/{f}")
        dr = t["inchikey"].astype(str).str[:14].isin(keys)
        replace(
            f"{d}/{f}", lambda p, t=t, dr=dr: t[~dr].to_parquet(p, index=False)
        )
        print(f"{MB}/{f}: dropped {int(dr.sum())} of {len(t)}")
    t = pd.read_csv(f"{d}/spectra_preview.csv", dtype=str)
    dr = t["inchikey"].astype(str).str[:14].isin(keys)
    replace(
        f"{d}/spectra_preview.csv", lambda p: t[~dr].to_csv(p, index=False)
    )
    for ds in SRC.values():
        d = f"{IN}/{ds}_{TAG}"
        link_copy(f"{IN}/{ds}", d)
        m = pd.read_parquet(f"{d}/ext_meta.parquet")
        kp = ~m.inchikey14.astype(str).str[:14].isin(keys).values
        for f in ("ext_mz.npy", "ext_in.npy"):
            a = np.load(f"{d}/{f}", allow_pickle=False)
            assert len(a) == len(m), f
            replace(f"{d}/{f}", lambda p, a=a: np.save(p, a[kp]))
        replace(
            f"{d}/ext_meta.parquet", lambda p: m[kp].to_parquet(p, index=False)
        )
        print(f"{ds}: dropped {int((~kp).sum())} of {len(m)}")
    print("query libraries:", P.lib.value_counts().to_dict())


if __name__ == "__main__":
    main()
