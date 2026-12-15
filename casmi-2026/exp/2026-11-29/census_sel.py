# 11-29: from the census of public notebooks (cand.parquet), the submittable non-base families and the datasets still to fetch for them. usage: census_sel.py DIR
import sys
from collections import Counter

import pandas as pd

D = sys.argv[1]
df = pd.read_parquet(f"{D}/cand.parquet")
ok = df[df["sub"] & df.reads & ~df.hidden & ~df.internet.fillna(False).astype(bool)].copy()
ok = ok[ok.n >= 40]
base = ok.data.str.contains("attributed-v4g-reproduction|casmi26-v3-models")
print("base-like", int(base.sum()), "families", ok[base].family.nunique(), "| non-base", int((~base).sum()), "families", ok[~base].family.nunique())
have = set("""bgunshui/casmi26-scorer-v2-model dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets dmitriigluzdov/casmi26-fold-safe-fpnet dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-natural-product-panel-benchmark dmitriigluzdov/casmi26-pubchem-popularity-prior heliosli/casmi26-analyticon-megx heliosli/casmi26-joint-ranker heliosli/casmi26-m5-v2d heliosli/casmi26-pxv2-deploy heliosli/casmi26-rr-v3 heliosli/casmi26-rt-np ishankarnick/casmi-scorer-x1full ishankarnick/casmi26-vt0 ishankarnick/casmi26-vtlp metric/rdkit-2026-3-3-wheel nakhun/casmi26-extlib2 prvsiyan/casmi26-self-trained-scorer-seeds qwertykeypadapple/casmi26-lotus-candidates samartalwar/casmi-2026-spectral-library-massbankharmonized sanpier/casmi-spectrum-model-v1 sanpier/catalogue-experiment-saner taeyangg4/casmi26-extlib-gnps-full taeyangg4/casmi26-fr3to25-clean takumuhata/casmi26-extlib""".split())
ok["inputs"] = ok.data + "|" + ok.kernels.fillna("") + "|" + ok.models.fillna("")
ok["new_ds"] = [";".join(sorted(set(x for x in s.split(";") if x) - have)) for s in ok.data]
nb = ok[~base]
reps = nb.sort_values("run").groupby(["family", "inputs"]).tail(1)
print("non-base reps", len(reps))
c = Counter(x for s in reps.new_ds for x in s.split(";") if x)
print("datasets to fetch for the non-base reps:", len(c))
for x, v in c.most_common():
    print("  ", v, x)
bb = ok[base]
r2 = bb[bb.new_ds != ""].sort_values("run").groupby("inputs").tail(1)
print("base-like with a dataset I do not have:", len(r2), "reps;", r2.family.nunique(), "families")
c2 = Counter(x for s in r2.new_ds for x in s.split(";") if x)
for x, v in c2.most_common():
    print("  ", v, x)
reps.to_parquet(f"{D}/reps_nonbase.parquet", index=False)
r2.to_parquet(f"{D}/reps_base_new.parquet", index=False)
r3 = bb[bb.new_ds == ""].sort_values("run").groupby("family").tail(1)
print("base-like families with nothing new:", len(r3))
r3.to_parquet(f"{D}/reps_base_fam.parquet", index=False)
