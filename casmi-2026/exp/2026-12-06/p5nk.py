"""H-P5NK (PLAN.md 12-06): where p5d1's chain gains on nk2f, by snapshot.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools):
    python exp/2026-12-06/p5nk.py OUT.json SET [SET ...]

For each set and each run (p5d1snap = casmi-own-p5d1 with snapshots,
n523snap = the 0.523 notebook with snapshots) prints the mean RR of the
set's molecules (the v4 groups) after every snapshot, raw and with the P5
drop of the same run (exp/2026-12-05/tailcut.p5). Also the share of
molecules whose answer is anywhere in the list (recall@25) and the mean
RR of the final lists of both runs per answer source when the run wrote
one. Reading only (PLAN.md H-P5NK); untrusted files are turned into keys
by the screening's child process.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "exp/2026-12-03")
sys.path.insert(0, "exp/2026-12-04")
sys.path.insert(0, "exp/2026-12-05")

RUNS = ("p5d1snap", "n523snap")


def main():
    """Write the table."""
    import allnb_hold as H
    import sameenv as E
    import tailcut as T

    out_path, sets = Path(sys.argv[1]), sys.argv[2:]
    res = {}
    for s in sets:
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        rows = [(s, m, grp[m], ans[m]) for m in mols]
        for run in RUNS:
            d = E.OWN / f"{run}@{s}"
            if not (d / "submission.csv").is_file():
                print(s, run, "missing", flush=True)
                continue
            ours = d / "neural_ours.parquet"
            snaps = T.snapshots(d)
            files = {k: p for k, p in sorted(snaps.items())}
            files["final"] = d / "submission.csv"
            tab = {}
            for name, f in files.items():
                x = E.key_lists(f, mols)
                raw = {(s, m): x.get(m, []) for m in mols}
                r = H.rr_of(raw, rows)
                rec = sum(1 for m in mols if ans[m] in raw[(s, m)][:25]) / len(mols)
                row = dict(mrr=round(float(r.mean()), 4), recall=round(rec, 4),
                           top1=round(float((r == 1).mean()), 4))
                if ours.is_file():
                    y = E.key_lists(T.p5(f, ours, d / f"p5_{f.name}"), mols)
                    dropped = {(s, m): y.get(m, []) for m in mols}
                    row["mrr_p5"] = round(float(H.rr_of(dropped, rows).mean()), 4)
                tab[str(name)] = row
                print(s, run, name, row, flush=True)
            res.setdefault(s, {})[run] = tab
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
