#!/usr/bin/env python3
"""11-27 H-STACK-509-PREP (PLAN.md): the H-STACK-NOVEL cell (tools/mknb.py --post stacknovel, weights stack505_w.json unchanged) run on a
finished chain's own files (evidence of exp/2026-11-25/lane_509.sh, fetched by exp/2026-11-27/fetch509.sh), scored against the CV answers.
usage: stack509.py SET [TAG=509] -> oof/stacknovel_<TAG>_<SET>.parquet (molecule_id, set, rr_chain, rr_novel) and a per-set table (paired, molecule bootstrap SE).
train for the keep rule: np* sets = the full competition train; cv2a/cv2b = train minus np-examples rows minus the A2/C3 answers (as the CV's own train)."""

import os, shutil, sys, tempfile, numpy as np, pandas as pd

sys.path.insert(0, "/mnt/c/Users/xlq/large/kg/casmi/tools")
import mknb as M, metric as ME
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
S = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else "509"
C = "/home/yuma/kg/casmi/work/chain"
rng = np.random.default_rng(0)
A = "np2b2" if S.startswith("np2b2") else S
a = pd.read_parquet(f"{C}/ans_{A}.parquet")


def raw14(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToInchiKey(m)[:14] if m else None


W = tempfile.mkdtemp(prefix="stack509_", dir=os.environ.get("TMPDIR", "/tmp"))
os.makedirs(f"{W}/input/w")
os.makedirs(f"{W}/input/comp")
for f in ("neural_ours.parquet", "neural_public.parquet"):
    shutil.copy(f"{C}/ev/w{TAG}_{S}/{f}", W)
shutil.copytree(f"{C}/ev/var_{TAG}_{S}", f"{W}/variants")
shutil.copy(f"{C}/sub_{TAG}_{S}.csv", f"{W}/submission.csv")
shutil.copy(
    "/home/yuma/kg/casmi/work/stack505/stack505_w.json", f"{W}/input/w/"
)
tr = pd.read_parquet(
    "/home/yuma/kg/casmi/data/train.parquet",
    columns=["ingest_lib", "inchikey14"],
)
if not S.startswith("np"):
    rm = {raw14(s) for s, st in zip(a.smiles, a.set) if st in ("A2", "C3")}
    tr = tr[(tr.ingest_lib != "enveda-np-examples") & ~tr.inchikey14.isin(rm)]
tr.drop_duplicates("inchikey14").to_parquet(f"{W}/input/comp/train.parquet")
exec(
    compile(
        M.post_cell("stacknovel", {})
        .replace("/kaggle/working", W)
        .replace("/kaggle/input", f"{W}/input"),
        "cell",
        "exec",
    ),
    {},
)
ans = dict(zip(a.molecule_id.astype(str), a.ik14c))


def rr(path):
    s = pd.read_csv(path)
    out = {}
    for m, v in zip(s.iloc[:, 0].astype(str), s.iloc[:, 1].fillna("")):
        if m not in ans:
            continue
        k = [ME.ik14(t) for t in str(v).split(";")[:25] if t]
        out[m] = 1 / (k.index(ans[m]) + 1) if ans[m] in k else 0.0
    return pd.Series(out)


b = (
    rr(f"{W}/submission_before_post.csv")
    if os.path.exists(f"{W}/submission_before_post.csv")
    else rr(f"{W}/submission.csv")
)
n = rr(f"{W}/submission.csv")
t = pd.DataFrame(dict(rr_chain=b, rr_novel=n))
t["set"] = a.set_index(a.molecule_id.astype(str)).set.reindex(t.index)
t.index.name = "molecule_id"
t.reset_index().to_parquet(
    f"/mnt/c/Users/xlq/large/kg/casmi/oof/stacknovel_{TAG}_{S}.parquet",
    index=False,
)


def bs(x):
    x = np.asarray(x)
    return x.mean(), np.std(
        [rng.choice(x, len(x)).mean() for _ in range(2000)]
    )


for st, g in [("ALL", t)] + list(t.groupby("set")):
    x = g.rr_novel - g.rr_chain
    m, se = bs(x)
    print(
        f"STACKNOVEL {TAG} {S} {st:4s} n {len(g):3d} chain {g.rr_chain.mean():.4f} novel {g.rr_novel.mean():.4f} d {m:+.4f} se {se:.4f} up {(x > 0).sum()} dn {(x < 0).sum()}"
    )
shutil.rmtree(W)
