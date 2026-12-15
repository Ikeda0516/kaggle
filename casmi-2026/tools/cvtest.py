#!/usr/bin/env python3
"""Trust CV queries in the competition's file format (11-16), for running a whole public pipeline unchanged in the keyless box
(tools/dbox.sh; what the pipeline needs: research/kaggle/20261116-base-runtime.md), and the scoring of the submission.csv that comes back.
  build: A = every enveda-np-examples molecule (train rows), C2 / C3 = samples of query set C (Enveda-180 Zenodo structures not in train,
         timsTOF; exp/2026-11-16/build_c.py's spectra) with / without a PubChem CID (the stand-ins of novelty classes 2 / 3).
         Positive-mode m/z (precursor and fragments) are lowered by 0.000548 Da, as the host said the hidden test's are (D 748882), and
         rounded to 4 decimals like the competition's files. Zenodo rows are converted as train's enveda-180 rows were (checked 11-16 on
         one molecule: m/z rounded to 4 decimals, intensities / the base peak, the base peak kept, |CE| as a list).
         -> OUT/test.parquet, OUT/sample_submission.csv (exactly the test's molecule ids), OUT/train.parquet (train without --drop_lib,
            default enveda-np-examples: A's own spectra must not be in the library); the answers stay on the keyed side (--answers).
  score: SUBMISSION (untrusted data: read as text with a size limit, never evaluated) against the answers -> per-molecule reciprocal ranks.
  cvtest.py build --out DIR --answers FILE [--n_c2 150 --n_c3 150 --seed 0 --no_a --no_train --a_blind 0|1]
  cvtest.py score --sub submission.csv --answers FILE --out oof/base_<run>.parquet
Tests: tests/test_cvtest.py."""

import argparse, csv, hashlib, os, sys
import numpy as np, pandas as pd

MCORR = 0.000548
TEST_COLS = [
    "molecule_id",
    "spectrum_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_ev",
    "collision_energy_orig_units",
]
D = "/home/yuma/kg/casmi"


def mol_ids(keys, salt="cv1"):
    """key -> 'm_' + 6 hex digits, stable for a salt; a collision takes the next hash"""
    out = {}
    used = set()
    for k in sorted(set(keys)):
        n = 0
        while True:
            i = "m_" + hashlib.md5(f"{salt}|{k}|{n}".encode()).hexdigest()[:6]
            if i not in used:
                break
            n += 1
        used.add(i)
        out[k] = i
    return out


def spec_id(src):
    return "s_" + hashlib.md5(str(src).encode()).hexdigest()[:8]


def corrected(mzs, prec, positive):
    s = MCORR if positive else 0.0
    return [round(float(x) - s, 4) for x in mzs], round(float(prec) - s, 4)


def _ce(orig):
    if (
        orig is None
        or (isinstance(orig, float) and np.isnan(orig))
        or str(orig).strip() in ("", "nan", "None")
    ):
        return None, []
    vals = []
    for x in (
        str(orig).replace("[", " ").replace("]", " ").replace(",", " ").split()
    ):
        try:
            vals.append(abs(float(x)))
        except ValueError:
            return str(orig), []
    return str(orig), vals


def _none(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def _frame(rows):
    """object columns, so that a missing text stays None (pandas would turn it into NaN)"""
    return pd.DataFrame(
        {
            c: pd.Series([r[i] for r in rows], dtype=object)
            for i, c in enumerate(TEST_COLS)
        }
    )


def from_zenodo_rows(z, mid):
    """z: Zenodo rows (index = the Zenodo row number); mid: row number -> molecule_id"""
    rows = []
    for r, x in z.iterrows():
        pos = "neg" not in str(x.ionmode).lower()
        it = np.array([float(v) for v in x.intensities], np.float64)
        bp = float(it.max()) if len(it) else 0.0
        mz, pr = corrected(x.mzs, x.pepmass, pos)
        co, ce = _ce(x.collision_energies)
        rows.append(
            (
                mid[r],
                spec_id(f"zen:{r}"),
                mz,
                [float(v) for v in (it / bp if bp > 0 else it)],
                bp,
                x.adduct,
                "positive" if pos else "negative",
                "timsTOF",
                pr,
                co,
                ce,
                "eV" if co is not None else None,
            )
        )
    return _frame(rows)


def from_train_rows(t, mid):
    """t: train rows (index = the row number in train.parquet); mid: row number -> molecule_id"""
    rows = []
    for r, x in t.iterrows():
        pos = x.ionization_mode == "positive"
        mz, pr = corrected(x.ms2_mzs, x.precursor_mz, pos)
        ce = (
            []
            if _none(x.collision_energy_ev) is None
            else [float(v) for v in x.collision_energy_ev]
        )
        rows.append(
            (
                mid[r],
                spec_id(f"train:{r}"),
                mz,
                [float(v) for v in x.ms2_normalized_intensities],
                float(x.base_peak_intensity),
                x.adduct,
                x.ionization_mode,
                x.instrument_type,
                pr,
                _none(x.collision_energy_orig),
                ce,
                _none(x.collision_energy_orig_units),
            )
        )
    return _frame(rows)


def write_test(df, out):
    import pyarrow as pa, pyarrow.parquet as pq

    df = df.sort_values(
        ["molecule_id", "spectrum_id"], kind="stable"
    ).reset_index(drop=True)
    L = pa.list_(pa.float64())
    S = pa.large_string()
    sch = pa.schema(
        [
            ("molecule_id", S),
            ("spectrum_id", S),
            ("ms2_mzs", L),
            ("ms2_normalized_intensities", L),
            ("base_peak_intensity", pa.float64()),
            ("adduct", S),
            ("ionization_mode", S),
            ("instrument_type", S),
            ("precursor_mz", pa.float64()),
            ("collision_energy_orig", S),
            ("collision_energy_ev", L),
            ("collision_energy_orig_units", S),
        ]
    )
    pq.write_table(
        pa.Table.from_pydict(
            {c: [_none(v) for v in df[c].tolist()] for c in TEST_COLS},
            schema=sch,
        ),
        os.path.join(out, "test.parquet"),
    )
    ids = sorted(df.molecule_id.unique())
    pd.DataFrame(
        {"molecule_id": ids, "smiles": [";".join(["CCO"] * 25)] * len(ids)}
    ).to_csv(os.path.join(out, "sample_submission.csv"), index=False)
    return len(ids)


def copy_train_without(
    src, dst, drop_libs=("enveda-np-examples",), drop_mask=None
):
    """train.parquet row group by row group, without the rows of some libraries and (11-16, H-BASE2) without the rows of drop_mask
    (bool per row of the file: every spectrum of the structures that must be unseen); returns the rows written"""
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

    pf = pq.ParquetFile(src)
    n = 0
    tmp = str(dst) + ".tmp"
    off = 0
    assert drop_mask is None or len(drop_mask) == pf.metadata.num_rows, (
        "drop_mask must have one entry per row of the file"
    )
    with pq.ParquetWriter(tmp, pf.schema_arrow) as w:
        for g in range(pf.metadata.num_row_groups):
            tb = pf.read_row_group(g)
            keep = pc.invert(
                pc.is_in(
                    tb.column("ingest_lib"),
                    value_set=pa.array(
                        list(drop_libs),
                        type=tb.schema.field("ingest_lib").type,
                    ),
                )
            )
            if drop_mask is not None:
                keep = pc.and_(
                    keep,
                    pa.array(
                        ~np.asarray(drop_mask[off : off + tb.num_rows], bool)
                    ),
                )
            off += tb.num_rows
            tb = tb.filter(keep)
            n += tb.num_rows
            if tb.num_rows:
                w.write_table(tb)
    os.replace(tmp, dst)
    return n


def a_half(keys, seed=0):
    """key -> 0 / 1: a fixed split of A's structures into two halves (order of a salted md5), for H-BASE2: one half keeps its other-library
    spectra in train (novelty class 1), the other half loses every train spectrum of its structures (class 2: in the pool, no spectrum)"""
    ks = sorted(
        set(keys),
        key=lambda k: hashlib.md5(f"half{seed}|{k}".encode()).hexdigest(),
    )
    return {k: i % 2 for i, k in enumerate(ks)}


def sample_c(sc, n2, n3, seed=0):
    """sc: C's structures with has_cid -> (ik14c, set) of n2 with a PubChem CID (C2) and n3 without (C3)"""
    rng = np.random.default_rng(seed)
    out = []
    for name, sub, n in (
        ("C2", sc[sc.has_cid], n2),
        ("C3", sc[~sc.has_cid], n3),
    ):
        k = np.array(sorted(sub.ik14c))
        pick = k if n >= len(k) else np.sort(rng.choice(k, n, replace=False))
        out.append(pd.DataFrame({"ik14c": pick, "set": name}))
    return pd.concat(out, ignore_index=True)


def score(sub_path, answers, max_bytes=50 << 20):
    """answers: molecule_id, set, smiles. The submission is read as text: the first row of a molecule counts, 25 guesses at most"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import metric as M

    guesses = {}
    if os.path.isfile(sub_path) and not os.path.islink(sub_path):
        if os.path.getsize(sub_path) > max_bytes:
            raise ValueError(f"{sub_path}: larger than {max_bytes} bytes")
        want = set(answers.molecule_id)
        csv.field_size_limit(max_bytes)
        with open(
            sub_path, newline="", encoding="utf-8", errors="replace"
        ) as f:
            for row in csv.DictReader(f):
                m = row.get("molecule_id")
                s = row.get("smiles")
                if m in want and m not in guesses and isinstance(s, str):
                    guesses[m] = [g.strip() for g in s.split(";")[:25]]
    rows = []
    for m, st, smi in zip(answers.molecule_id, answers.set, answers.smiles):
        k = M.ik14(smi)
        g = guesses.get(m, [])
        rr = 0.0
        for i, x in enumerate(g):
            if x and len(x) < 2000 and M.ik14(x) == k:
                rr = 1.0 / (i + 1)
                break
        rows.append((m, st, rr, len(g)))
    return pd.DataFrame(rows, columns=["molecule_id", "set", "rr", "n_guess"])


def c_rows(meta, train_keys, adducts, keys_of):
    """exp/2026-11-16/build_c.py's choice of spectra, again: (Zenodo row numbers, their keys); at most 5 per molecule, seed 0"""
    meta = meta.copy()
    meta["ik14c"] = meta.smiles.map(keys_of)
    ok = (
        meta.ik14c.notna()
        & ~meta.ik14c.isin(train_keys)
        & meta.adduct.isin(adducts)
        & meta.instrument.fillna("").str.contains("timsTOF")
    )
    rng = np.random.default_rng(0)
    rows = []
    for k, g in meta[ok].groupby("ik14c", sort=True):
        r = np.sort(g.index.values)
        rows += list(
            np.sort(rng.choice(r, 5, replace=False)) if len(r) > 5 else r
        )
    rows = np.array(sorted(rows))
    return rows, meta.ik14c.values[rows]


def build(a):
    import pyarrow.parquet as pq
    from multiprocessing import Pool

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import metric as M, fpmodel as F

    os.makedirs(a.out, exist_ok=True)
    parts = []
    ans = []
    drop_mask = None
    Z = f"{D}/ext/zenodo_21346580/enveda-180.parquet"
    meta = pq.read_table(
        Z,
        columns=[
            "smiles",
            "adduct",
            "ionmode",
            "instrument",
            "pepmass",
            "collision_energies",
            "pubchem_cid",
        ],
    ).to_pandas()
    us = meta.smiles.dropna().unique()
    with Pool(14) as p:
        keys_of = dict(zip(us, p.map(M.ik14, us.tolist(), chunksize=2000)))
    st = pd.read_parquet(f"{D}/work/structs.parquet")
    rows, rkeys = c_rows(meta, set(st.ik14c), F.ADDUCT_LIST, keys_of)
    zc = np.load(f"{D}/work/cv/queries_C.npz", allow_pickle=False)
    assert (
        len(rows) == len(zc["mol"])
        and (np.array(["C_" + k for k in rkeys]) == zc["mol"]).all()
        and np.allclose(
            meta.pepmass.astype(np.float64).values[rows], zc["prec"], atol=1e-3
        )
    ), "the spectra are not exp/2026-11-16/build_c.py's"
    cid = (
        meta.pubchem_cid.fillna("")
        .astype(str)
        .str.strip()
        .replace({"nan": "", "None": ""})
        != ""
    )
    sc = pd.read_parquet(f"{D}/work/cv/structs_C.parquet")
    has = pd.Series(cid.values[rows]).groupby(rkeys).max()
    sc["has_cid"] = sc.ik14c.map(has).astype(bool)
    pick = sample_c(sc, a.n_c2, a.n_c3, a.seed)
    keys = list(pick.ik14c)
    qa = (
        pd.read_parquet(f"{D}/work/cv/queries_A.parquet")
        if not a.no_a
        else pd.DataFrame({"row": [], "ik14c": []})
    )
    ids = mol_ids(keys + list(qa.ik14c.unique()), salt=f"cv{a.seed}")
    sel = rows[np.isin(rkeys, keys)]
    selk = rkeys[np.isin(rkeys, keys)]
    want = set(sel.tolist())
    got = {}
    off = 0
    for batch in pq.ParquetFile(Z).iter_batches(
        batch_size=20000, columns=["mzs", "intensities"]
    ):
        nb = batch.num_rows
        loc = [r - off for r in sel if off <= r < off + nb]
        if loc:
            tb = batch.take(loc)
            for r, x, y in zip(
                loc, tb.column(0).to_pylist(), tb.column(1).to_pylist()
            ):
                got[off + r] = (x or [], y or [])
        off += nb
    zf = meta.loc[
        sel, ["pepmass", "adduct", "ionmode", "collision_energies", "smiles"]
    ].copy()
    zf["mzs"] = [got[r][0] for r in sel]
    zf["intensities"] = [got[r][1] for r in sel]
    parts.append(from_zenodo_rows(zf, {r: ids[k] for r, k in zip(sel, selk)}))
    smi = dict(zip(sc.ik14c, sc.smiles))
    ans += [(ids[k], s, k, smi[k]) for k, s in zip(pick.ik14c, pick.set)]
    if len(qa):
        cols = [
            "normalized_smiles",
            "ionization_mode",
            "instrument_type",
            "adduct",
            "precursor_mz",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "base_peak_intensity",
            "collision_energy_ev",
            "collision_energy_orig",
            "collision_energy_orig_units",
            "ingest_lib",
        ]
        pf = pq.ParquetFile(f"{D}/data/train.parquet")
        need = np.sort(qa.row.values)
        fr = []
        off = 0
        for g in range(pf.metadata.num_row_groups):
            nb = pf.metadata.row_group(g).num_rows
            loc = need[(need >= off) & (need < off + nb)] - off
            if len(loc):
                d = pf.read_row_group(g, columns=cols).take(loc).to_pandas()
                d.index = loc + off
                fr.append(d)
            off += nb
        ta = pd.concat(fr)
        assert (ta.ingest_lib == "enveda-np-examples").all() and len(
            ta
        ) == len(qa)
        k_of_row = dict(zip(qa.row, qa.ik14c))
        parts.append(
            from_train_rows(ta, {r: ids[k_of_row[r]] for r in ta.index})
        )
        half = a_half(qa.ik14c.unique(), a.seed)
        blind = {
            k
            for k, h in half.items()
            if a.a_blind in ("0", "1") and h == int(a.a_blind)
        }
        first = ta.groupby(ta.index.map(k_of_row)).normalized_smiles.first()
        ans += [
            (
                ids[k],
                ("A2" if k in blind else "A1") if a.a_blind != "none" else "A",
                k,
                first[k],
            )
            for k in sorted(first.index)
        ]
        if blind:
            tm = np.load(f"{D}/work/train_meta.npz")
            drop_mask = np.isin(
                tm["struct"], np.where(st.ik14c.isin(blind).values)[0]
            )
            print(
                f"blind half {a.a_blind}: {len(blind)} structures, {int(drop_mask.sum())} train rows dropped"
            )
    n = write_test(pd.concat(parts, ignore_index=True), a.out)
    A = pd.DataFrame(ans, columns=["molecule_id", "set", "ik14c", "smiles"])
    assert A.molecule_id.is_unique and len(A) == n
    os.makedirs(os.path.dirname(os.path.abspath(a.answers)), exist_ok=True)
    A.to_parquet(a.answers, index=False)
    print(
        f"test: {n} molecules {A.set.value_counts().to_dict()}, {sum(len(p) for p in parts)} spectra -> {a.out}; answers -> {a.answers}"
    )
    if not a.no_train:
        print(
            "train rows written:",
            copy_train_without(
                f"{D}/data/train.parquet",
                os.path.join(a.out, "train.parquet"),
                tuple(a.drop_lib),
                drop_mask,
            ),
        )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "score"))
    ap.add_argument("--out")
    ap.add_argument("--answers", required=True)
    ap.add_argument("--n_c2", type=int, default=150)
    ap.add_argument("--n_c3", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_a", action="store_true")
    ap.add_argument("--no_train", action="store_true")
    ap.add_argument("--drop_lib", nargs="*", default=["enveda-np-examples"])
    ap.add_argument("--sub")
    ap.add_argument(
        "--a_blind",
        choices=("none", "0", "1"),
        default="none",
        help="H-BASE2: this half of A loses every train spectrum of its structures (set A2), the other half is A1",
    )
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a)
    else:
        r = score(a.sub, pd.read_parquet(a.answers))
        r.to_parquet(a.out, index=False)
        print(
            f"all {r.rr.mean():.4f} (n {len(r)}) | "
            + " | ".join(
                f"{s} {g.rr.mean():.4f} (n {len(g)}, hit1 {(g.rr == 1).mean():.3f}, hit25 {(g.rr > 0).mean():.3f})"
                for s, g in r.groupby("set")
            )
        )


if __name__ == "__main__":
    main()
