"""11-24 H-MSGPT: agreement of tools/subform.py with NPLIB1's own peak formulas (test split), on the peaks they annotated."""

import sys, numpy as np, pyarrow.parquet as pq

sys.path.insert(0, "tools")
import subform as S

t = pq.read_table(
    "/home/yuma/kg/casmi/ext/msgpt/assets/ms-gpt-assets/data/benchmarks/nplib1/test/part-00000.parquet"
).to_pylist()[:200]
agree = tot = got = 0
for r in t:
    pf = r["peak_formula"]
    shift = S.ADDUCT[r["adduct"]][0]
    mz = [m + shift for m in pf["formula_mass_no_adduct"]]
    a = S.annotate(r["formula"], r["adduct"], mz, pf["inten"])
    tot += len(pf["formula"])
    got += len(a["formula"])
    mine = dict(zip(a["formula_mass_no_adduct"], a["formula"]))
    agree += sum(S.fmt(S.parse(f)) in a["formula"] for f in pf["formula"])
print(
    f"their peaks {tot}, mine annotated {got}, same formula {agree} ({agree / tot:.3f})"
)
import pandas as pd

d = pd.read_parquet("/home/yuma/kg/casmi/work/cv/np2b2_comp/test.parquet")
print(d.columns.tolist())
print(
    d.adduct.value_counts().head(8).to_dict(), len(d), d.molecule_id.nunique()
)
