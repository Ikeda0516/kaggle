"""12-06: the census representatives that the ALLNB plan does not cover yet.

usage: python -I exp/2026-12-06/census_delta.py SCAN OLD_PLAN.tsv OUT.tsv

SCAN is the 12-06 census_scan/cand/sel output (2,436 notebooks: the 11-29
list + 495 new). A representative (a = differs from the base, b = base +
data we lack, c = one per base family) is new when its reference is not in
the old plan and no notebook of the old plan has the same family and the
same inputs (data | kernels | models). Writes OUT.tsv: tag, ref, family,
inputs, new_ds. Reads parquet files only; nothing is run.
"""

import sys
from pathlib import Path

import pandas as pd


def key(r):
    """Return the (family, inputs) key of a row."""
    return (int(r.family), "|".join([r.data or "", r.kernels or "", r.models or ""]))


def main():
    """Write the list."""
    scan, old_plan, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    old = {l.split("\t")[1].strip().lower() for l in old_plan.read_text().splitlines() if "\t" in l}
    cand = pd.read_parquet(scan / "cand.parquet")
    cand["k"] = [key(r) for r in cand.itertuples()]
    covered = set(cand[cand.ref.str.lower().isin(old)].k)
    fam_old = {k[0] for k in covered}
    rows = []
    for tag, name in (("a", "reps_nonbase"), ("b", "reps_base_new"), ("c", "reps_base_fam")):
        df = pd.read_parquet(scan / f"{name}.parquet")
        for r in df.itertuples():
            k = key(r)
            if r.ref.lower() in old or k in covered:
                continue
            if tag == "c" and k[0] in fam_old:
                continue  # one per base family, and the family is in the plan
            rows.append(dict(tag=tag, ref=r.ref, family=k[0], inputs=k[1],
                             new_ds=getattr(r, "new_ds", "")))
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print("old plan", len(old), "covered keys", len(covered), "new reps", len(rows),
          pd.Series([r["tag"] for r in rows]).value_counts().to_dict())


if __name__ == "__main__":
    main()
