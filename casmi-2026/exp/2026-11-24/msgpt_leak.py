"""11-24 E-22: overlap of MS-GPT's training structures (NPLIB1 train/val; MIST/MS-GPT were trained on NPLIB1 or MassSpecGym) with our answers."""

import glob, pandas as pd, pyarrow.parquet as pq

A = "/home/yuma/kg/casmi/ext/msgpt/assets/ms-gpt-assets/data/benchmarks"
C = "/home/yuma/kg/casmi/work/chain"


def keys(pat):
    s = set()
    for f in glob.glob(pat):
        s |= set(
            x[:14]
            for x in pq.read_table(f, columns=["inchikey"])
            .column("inchikey")
            .to_pylist()
            if x
        )
    return s


npl = keys(f"{A}/nplib1/train/*.parquet") | keys(f"{A}/nplib1/val/*.parquet")
npt = keys(f"{A}/nplib1/test/*.parquet")
msg = keys(f"{A}/massspecgym/test/*.parquet")
print("NPLIB1 train+val", len(npl), "test", len(npt), "| MSG test", len(msg))
for n in ("np2b2", "cv2a", "cv2b"):
    a = pd.read_parquet(f"{C}/ans_{n}.parquet")
    for st, g in a.groupby("set"):
        k = set(g.ik14c.astype(str))
        print(
            n,
            st,
            len(k),
            "in NPLIB1 train/val",
            len(k & npl),
            "in NPLIB1 test",
            len(k & npt),
            "in MSG test",
            len(k & msg),
        )
