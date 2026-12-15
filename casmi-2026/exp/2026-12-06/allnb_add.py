"""12-06: add the new census representatives to the ALLNB plan (text only).

usage: python -I exp/2026-12-06/allnb_add.py DELTA.tsv CENSUS_NB OLD_PLAN.tsv OUT

DELTA.tsv is exp/2026-12-06/census_delta.py's list. Each new representative
gets the next id with the tag d (after any d id in the old plan) and
OUT/nb/<id>/{nb.ipynb,meta.json} like exp/2026-11-29/allnb_plan.py writes.
OUT/plan_add.tsv holds the lines to append to the plan. A reference
already in the old plan, or without a notebook text, is skipped. Nothing
is run. Tests: tests/test_allnb_add.py.
"""

import csv
import json
import re
import sys
from pathlib import Path

def split(s):
    return [x for x in (s or "").split(";") if x]


def build(delta, nbdir, old_plan, out):
    """Write the notebooks and return the plan lines to append."""
    old = [l.split("\t") for l in Path(old_plan).read_text().splitlines() if "\t" in l]
    refs = {r.strip().lower() for _, r in old}
    n = max([int(m.group(1)) for i, _ in old if (m := re.fullmatch(r"d(\d+)", i))] + [0])
    lines = []
    for row in csv.DictReader(Path(delta).open(), delimiter="\t"):
        ref = row["ref"]
        if ref.lower() in refs:
            continue
        text = text_of(Path(nbdir) / ref.replace("/", "__"))
        if text is None:
            print("no notebook", ref)
            continue
        refs.add(ref.lower())
        n += 1
        i = f"d{n:03d}"
        data, kernels, models = (row["inputs"].split("|") + ["", "", ""])[:3]
        d = Path(out) / "nb" / i
        d.mkdir(parents=True, exist_ok=True)
        (d / "nb.ipynb").write_text(text, encoding="utf-8")
        meta = dict(ref=ref, data=split(data), kernels=split(kernels),
                    models=split(models), family=int(row["family"]))
        (d / "meta.json").write_text(json.dumps(meta))
        lines.append(f"{i}\t{ref}\n")
    (Path(out) / "plan_add.tsv").write_text("".join(lines))
    return lines


def text_of(folder):
    """Return the .ipynb text of a folder (valid JSON), else None."""
    if not folder.is_dir():
        return None
    for f in sorted(folder.glob("*.ipynb")):
        t = f.read_text(encoding="utf-8", errors="replace")
        try:
            json.loads(t)
        except ValueError:
            continue
        return t
    for f in sorted(folder.glob("*.py")):  # a script becomes one cell (allnb_plan.py)
        cell = dict(cell_type="code", execution_count=None, id="c0", metadata={},
                    outputs=[], source=f.read_text(encoding="utf-8", errors="replace"))
        return json.dumps(dict(cells=[cell], metadata={}, nbformat=4, nbformat_minor=5))
    return None


if __name__ == "__main__":
    print(len(build(*sys.argv[1:5])), "notebooks added")
