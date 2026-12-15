# 11-27: a look at the visible test.parquet (columns, adducts, instruments, spectra per molecule) and the column names of train.parquet.
import pandas as pd, pyarrow.parquet as pq

t = pd.read_parquet("/home/yuma/kg/casmi/data/test.parquet")
print(t.shape, list(t.columns))
print(t.head(2).T.to_string()[:1500])
for c in [
    "adduct",
    "precursor_type",
    "instrument",
    "instrument_type",
    "library",
    "source",
]:
    if c in t.columns:
        print(c, t[c].value_counts().head(12).to_dict())
mc = [c for c in t.columns if "molecule" in c]
if mc:
    print(
        "molecules",
        t[mc[0]].nunique(),
        "spectra/mol",
        t.groupby(mc[0]).size().describe().round(2).to_dict(),
    )
print(
    pq.ParquetFile("/home/yuma/kg/casmi/data/train.parquet").schema_arrow.names
)
