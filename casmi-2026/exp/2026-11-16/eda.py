"""11-16 first look at the CASMI data (columns without the peak arrays). Run: tools/dock.sh run python exp/2026-11-16/eda.py"""

import pyarrow.parquet as pq, pandas as pd, numpy as np

D = "/home/yuma/kg/casmi/data"
pf = pq.ParquetFile(f"{D}/train.parquet")
print(
    "train schema:",
    pf.schema_arrow.names,
    "rows",
    pf.metadata.num_rows,
    "row groups",
    pf.metadata.num_row_groups,
)
cols = [
    "inchikey14",
    "ingest_lib",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_ev",
    "molecular_formula",
    "num_peaks",
    "precursor_error_ppm",
    "normalized_smiles",
]
t = pq.read_table(f"{D}/train.parquet", columns=cols).to_pandas()
print(
    "unique ik14",
    t.inchikey14.nunique(),
    "unique smiles",
    t.normalized_smiles.nunique(),
)
g = t.groupby("ingest_lib").agg(
    spectra=("inchikey14", "size"), structs=("inchikey14", "nunique")
)
print(g.sort_values("spectra", ascending=False))
lib_sets = t.groupby("ingest_lib").inchikey14.apply(set)
np_ex = lib_sets["enveda-np-examples"]
print(
    "enveda-np-examples structures also in other libs:",
    {
        k: len(np_ex & v)
        for k, v in lib_sets.items()
        if k != "enveda-np-examples"
    },
)
others = set().union(
    *[v for k, v in lib_sets.items() if k != "enveda-np-examples"]
)
print("np-examples in any other lib:", len(np_ex & others), "of", len(np_ex))
e180 = lib_sets["enveda-180"]
print(
    "enveda-180 structures in non-enveda libs:",
    len(
        e180
        & set().union(
            *[v for k, v in lib_sets.items() if not k.startswith("enveda")]
        )
    ),
    "of",
    len(e180),
)
print("adducts top:", t.adduct.value_counts().head(12).to_dict())
print("ionization:", t.ionization_mode.value_counts().to_dict())
print(
    "num_peaks quantiles:",
    t.num_peaks.quantile([0.1, 0.5, 0.9, 0.99]).to_dict(),
)
print(
    "spectra per structure quantiles:",
    t.groupby("inchikey14").size().quantile([0.5, 0.9, 0.99]).to_dict(),
)
te = pd.read_parquet(f"{D}/test.parquet")
print("test:", te.shape, list(te.columns))
print(te.groupby("molecule_id").size().describe().to_dict())
print(te.adduct.value_counts().to_dict())
ss = pd.read_csv(f"{D}/sample_submission.csv")
print("sample_submission:", ss.shape, ss.head(2).to_dict("records"))
# the visible test is made of train examples: which library do its spectra come from?
tr_ids = pq.read_table(
    f"{D}/train.parquet", columns=["spectrum_id", "ingest_lib", "inchikey14"]
).to_pandas()
m = te[["spectrum_id", "molecule_id"]].merge(
    tr_ids, on="spectrum_id", how="left"
)
print(
    "visible test spectra found in train by spectrum_id:",
    m.ingest_lib.notna().sum(),
    "| libs",
    m.ingest_lib.value_counts().to_dict(),
)
