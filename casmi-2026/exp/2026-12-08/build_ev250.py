"""12-08 H-EV250 (PLAN.md; user 12-08 18:27 prompt 「学習データとテストデータの分割をまねる」): a CV set like the hidden test's class 1.

Query = every enveda-np-examples spectrum of train.parquet (250 structures, 1,184 spectra, timsTOF, the hidden test's source and
processing), turned into test rows by tools/cvtest.from_train_rows (the host's positive-ion m/z correction, as Trust CV v1's set A).
Library = train.parquet without the enveda-np-examples rows (tools/cvtest.copy_train_without): the structures keep their spectra
from the other libraries (all 250 are in GNPS / RIKEN / MoNA / ..., exp/2026-12-08/avshift.py), as class 1 does. The chain's mounted
spectral libraries stay as they are (no filtered copies: class 1 has library spectra).
Known leak: public pretrained scorers were trained on the full train.parquet, these 1,184 spectra included. Read the results as
class 1 with that caveat.
Outputs: $B/in/ev250_comp/{test.parquet, sample_submission.csv, train.parquet}, ~/kg/casmi/work/chain/ans_ev250.parquet.
Run on DL-BoxII: PYTHONPATH=~/casmi/tools ~/ntl/.venv/bin/python exp/2026-12-08/build_ev250.py
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.expanduser("~/casmi/tools"))

import cvtest as T  # noqa: E402
import metric as M  # noqa: E402

B = "/var/tmp/casmi_base"
IN = f"{B}/in"
K = os.path.expanduser("~/kg/casmi")
LIB = "enveda-np-examples"


def main():
    """Write the set."""
    src = f"{IN}/comp_full/train.parquet"
    t = pd.read_parquet(src)
    t = t[t.ingest_lib == LIB]
    keys = {s: M.ik14(s) for s in t.normalized_smiles.unique()}
    t = t.assign(ik14c=t.normalized_smiles.map(keys))
    bad = t.ik14c.isna().sum()
    t = t[t.ik14c.notna()]
    ids = T.mol_ids(t.ik14c.tolist(), salt="ev250")
    mid = {r: ids[k] for r, k in zip(t.index, t.ik14c)}
    out = f"{IN}/ev250_comp"
    os.makedirs(out, exist_ok=True)
    n = T.write_test(T.from_train_rows(t, mid), out)
    rows = T.copy_train_without(src, f"{out}/train.parquet")
    u = t.drop_duplicates("ik14c")
    ans = pd.DataFrame({"molecule_id": [ids[k] for k in u.ik14c], "set": "E1", "ik14c": u.ik14c,
                        "smiles": u.normalized_smiles, "multiplex": False})
    ans.to_parquet(f"{K}/work/chain/ans_ev250.parquet", index=False)
    print(f"ev250: {n} molecules, {len(t)} spectra ({bad} without a key), library rows {rows} -> {out}")


if __name__ == "__main__":
    main()
