"""Write the screening's plan: one directory per notebook (text only).

usage: python -I exp/2026-11-29/allnb_plan.py SCANDIR NBDIR OUT
OUT/plan.tsv (id, reference), OUT/nb/<id>/{nb.ipynb,meta.json}. Order:
families that differ from the base, then the base with a data source we
do not have yet, then one notebook per family of the base. Scores and
votes play no part; within a group the notebooks that need no data set
that only one notebook uses go first only by the length of their inputs.
"""

import json
import sys
from pathlib import Path

import pandas as pd


def as_notebook(folder):
    """Return the notebook as JSON text (a script becomes one cell)."""
    for f in sorted(folder.glob("*.ipynb")):
        t = f.read_text(encoding="utf-8", errors="replace")
        try:
            json.loads(t)
        except ValueError:
            continue
        return t
    for f in sorted(folder.glob("*.py")):
        t = f.read_text(encoding="utf-8", errors="replace")
        cell = dict(
            cell_type="code",
            execution_count=None,
            id="c0",
            metadata={},
            outputs=[],
            source=t,
        )
        return json.dumps(
            dict(cells=[cell], metadata={}, nbformat=4, nbformat_minor=5)
        )
    return None


def main():
    """Write everything."""
    scan, nb, out = (Path(x) for x in sys.argv[1:4])
    plan, seen, n = [], set(), 0
    for tag, name in (
        ("a", "reps_nonbase"),
        ("b", "reps_base_new"),
        ("c", "reps_base_fam"),
    ):
        df = pd.read_parquet(scan / f"{name}.parquet")
        df["inputs_n"] = df.data.str.count(";")
        for _, r in df.sort_values(["inputs_n", "ref"]).iterrows():
            if r.ref in seen:
                continue
            seen.add(r.ref)
            text = as_notebook(nb / r.ref.replace("/", "__"))
            if text is None:
                print("no notebook", r.ref)
                continue
            n += 1
            i = f"{tag}{n:03d}"
            d = out / "nb" / i
            d.mkdir(parents=True, exist_ok=True)
            (d / "nb.ipynb").write_text(text, encoding="utf-8")
            meta = dict(
                ref=r.ref,
                data=[x for x in r.data.split(";") if x],
                kernels=[x for x in (r.kernels or "").split(";") if x],
                models=[x for x in (r.models or "").split(";") if x],
                family=int(r.family),
            )
            (d / "meta.json").write_text(json.dumps(meta))
            plan.append(f"{i}\t{r.ref}\n")
    (out / "plan.tsv").write_text("".join(plan))
    print(len(plan), "notebooks in the plan")


main()
