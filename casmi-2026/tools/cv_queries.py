"""Trust CV v0 of CASMI (PLAN.md, registered 11-16 before any result): the query sets and the library masks.
  A  = every enveda-np-examples spectrum (250 molecules; the test's instrument and processing)
  B  = n_struct structures measured on Q-TOF (instrument_type has "tof", not "tims"; non-Enveda libraries) that also have spectra from
       another instrument, disjoint from A; only the test's 10 adducts; at most per_mol Q-TOF spectra per molecule; fixed by the seed
  S1 (class 1): the library = train without the query spectra (the same structure measured elsewhere stays)
  S2 (class 2): the library = train without any spectrum of the query structures (the structure stays in the candidate DB)
A molecule is a canonical key (ik14c = tools/metric.ik14 of normalized_smiles). Rows are positions in train.parquet's file order.
Run: tools/dock.sh run python tools/cv_queries.py  ->  /home/yuma/kg/casmi/work/cv/{meta.parquet,queries_A.parquet,queries_B.parquet}
Tests: tests/test_cv_queries.py."""

import numpy as np, pandas as pd

TEST_ADDUCTS = {
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
}


def _qtof(t):
    it = t.instrument_type.fillna("").str.lower()
    return (
        it.str.contains("tof")
        & ~it.str.contains("tims")
        & ~t.ingest_lib.str.startswith("enveda")
    )


def queries_a(t):
    q = t.index[t.ingest_lib == "enveda-np-examples"]
    return pd.DataFrame(
        {
            "row": np.asarray(q),
            "ik14c": t.loc[q, "ik14c"].values,
            "mol": "A_" + t.loc[q, "ik14c"].values,
        }
    )


def queries_b(t, n_struct=2000, per_mol=5, seed=0, exclude=()):
    qt = _qtof(t)
    other = set(t.loc[~qt & ~t.ingest_lib.str.startswith("enveda"), "ik14c"])
    cand = t[
        qt
        & t.adduct.isin(TEST_ADDUCTS)
        & t.ik14c.isin(other)
        & ~t.ik14c.isin(set(exclude))
    ]
    keys = np.array(sorted(cand.ik14c.unique()))
    rng = np.random.default_rng(seed)
    pick = rng.choice(keys, size=min(n_struct, len(keys)), replace=False)
    out = []
    for k in sorted(pick):
        rows = np.sort(cand.index[cand.ik14c == k].values)
        if len(rows) > per_mol:
            rows = np.sort(rng.choice(rows, size=per_mol, replace=False))
        out.append(pd.DataFrame({"row": rows, "ik14c": k, "mol": "B_" + k}))
    return pd.concat(out, ignore_index=True)


def library_mask(t, q, scenario):
    if scenario == "S1":
        m = np.ones(len(t), bool)
        m[q.row.values] = False
        return pd.Series(m, index=t.index)
    if scenario == "S2":
        return ~t.ik14c.isin(set(q.ik14c))
    raise ValueError(scenario)


def main():
    import pyarrow.parquet as pq

    D = "/home/yuma/kg/casmi"
    t = pq.read_table(
        f"{D}/data/train.parquet",
        columns=[
            "ingest_lib",
            "instrument_type",
            "adduct",
            "normalized_smiles",
            "inchikey14",
        ],
    ).to_pandas()
    keys = (
        pd.read_parquet(f"{D}/work/canon_ik14.parquet")
        .set_index("normalized_smiles")
        .ik14c
    )
    t["ik14c"] = t.normalized_smiles.map(keys).values
    assert t.ik14c.notna().all()
    import os

    os.makedirs(f"{D}/work/cv", exist_ok=True)
    t[["ingest_lib", "instrument_type", "adduct", "ik14c"]].to_parquet(
        f"{D}/work/cv/meta.parquet"
    )
    a = queries_a(t)
    b = queries_b(t, exclude=set(a.ik14c))
    a.to_parquet(f"{D}/work/cv/queries_A.parquet", index=False)
    b.to_parquet(f"{D}/work/cv/queries_B.parquet", index=False)
    for n, q in (("A", a), ("B", b)):
        print(
            f"{n}: {q.mol.nunique()} molecules, {len(q)} spectra; libs {t.loc[q.row, 'ingest_lib'].value_counts().head(6).to_dict()}; "
            f"S1 library {library_mask(t, q, 'S1').sum()} spectra, S2 {library_mask(t, q, 'S2').sum()}"
        )


if __name__ == "__main__":
    main()
