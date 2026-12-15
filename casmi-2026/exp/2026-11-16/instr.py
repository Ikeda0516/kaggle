"""11-16: which non-Enveda spectra look like the test (timsTOF / Q-TOF, positive and negative), to widen the CV queries beyond np-examples."""

import pyarrow.parquet as pq, pandas as pd

t = pq.read_table(
    "/home/yuma/kg/casmi/data/train.parquet",
    columns=["ingest_lib", "instrument_type", "inchikey14", "adduct"],
).to_pandas()
t["it"] = t.instrument_type.fillna("<null>").str.lower()
tims = t.it.str.contains("tims")
qtof = t.it.str.contains("tof") & ~tims
for name, m in [("timsTOF", tims), ("other TOF", qtof)]:
    s = t[m]
    print(f"== {name}: {len(s)} spectra, {s.inchikey14.nunique()} structures")
    print(
        s.groupby("ingest_lib")
        .agg(n=("inchikey14", "size"), k=("inchikey14", "nunique"))
        .sort_values("n", ascending=False)
        .head(8)
        .to_string()
    )
ne = t[~t.ingest_lib.str.startswith("enveda")]
print(
    "top instrument strings outside Enveda:",
    ne.it.value_counts().head(15).to_dict(),
)
