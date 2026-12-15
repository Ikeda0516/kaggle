"""12-13 Task 2: on the box lists, how many candidates are a published example for the metric (canonical tautomer key) but pass the pubex
cell (raw key)? Report only.  $PY exp/2026-12-14/pubex_leak.py examples250.parquet TAG ...     (DL-BoxII)"""
import csv
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path[:0] = ["tools"]
import metric  # noqa: E402

RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(1 << 24)
ex = pd.read_parquet(sys.argv[1])
raws, mks = set(ex.raw), set(ex.mk)
forms = {CalcMolFormula(Chem.MolFromSmiles(s)) for s in ex.normalized_smiles}
memo = {}


def keys(s):
    if s not in memo:
        m = Chem.MolFromSmiles(s)
        if m is None:
            memo[s] = (None, None)
        else:
            memo[s] = (Chem.MolToInchiKey(m)[:14], metric.ik14(s) if CalcMolFormula(m) in forms else None)
    return memo[s]


for tag in sys.argv[2:]:
    for st in ("np2b2f", "np3", "nk2f", "nkf", "ev250"):
        f = Path(f"/var/tmp/casmi_base/allnb/own/{tag}@{st}/submission.csv")
        if not f.is_file():
            continue
        n = caught = leak = leak5 = dup = 0
        ex_l = []
        for r in csv.DictReader(open(f, newline="")):
            n += 1
            g = [x.strip() for x in r["smiles"].split(";") if x.strip()][:25]
            k = [keys(x) for x in g]
            dup += len({a for a, _ in k}) < len(k)
            caught += any(a in raws for a, _ in k)
            hit = [i for i, (a, b) in enumerate(k) if b in mks and a not in raws]
            leak += bool(hit)
            leak5 += bool(hit) and hit[0] < 5
            ex_l += [(r["molecule_id"], i + 1, g[i]) for i in hit[:1]]
        print(tag, st, "lists", n, "with an example (raw key)", caught, "| leaks", leak, "in the top 5", leak5, "| lists with a raw-key duplicate", dup, ex_l[:4], flush=True)
