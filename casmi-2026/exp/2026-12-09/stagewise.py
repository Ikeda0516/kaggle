"""12-09 EXP-195: how each stage of a chain changes the answers' ranks (the snapshots snap_c*.csv of exp/2026-12-05/snapnb.py).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/stagewise.py OUT.json [TAG=s531snap] [SETS=np2b2f,np3,nk2f,nkf,ev250]
Per set and stage: MRR@25, answers at rank 1, answers in the top 25, the change from the previous stage (mean, answers up / down,
rank 1 lost / won). Tests: tests/test_stagewise.py."""

import json
import sys
from pathlib import Path

import numpy as np

TOP = 25


def rr_vec(lists, ans, mols, top=TOP):
    """RR@top per molecule (0 when the list is missing or lacks the answer)."""
    out = np.zeros(len(mols))
    for i, m in enumerate(mols):
        k = lists.get(m, [])[:top]
        if ans[m] in k:
            out[i] = 1.0 / (k.index(ans[m]) + 1)
    return out


def stage_rows(stages, ans):
    """stages: [(name, {mol: keys})] in run order; ans: {mol: key}. One row per stage."""
    mols = sorted(ans)
    rows, prev = [], None
    for name, lists in stages:
        r = rr_vec(lists, ans, mols)
        top1 = r == 1.0
        row = dict(stage=name, mrr=float(r.mean()), top1=int(top1.sum()), in25=int((r > 0).sum()))
        if prev is not None:
            pr, pt = prev
            row.update(d=float((r - pr).mean()), up=int((r > pr + 1e-12).sum()), down=int((r < pr - 1e-12).sum()),
                       top1_lost=int((pt & ~top1).sum()), top1_won=int((~pt & top1).sum()))
        rows.append(row)
        prev = (r, top1)
    return rows


def answers_of(s):
    import pandas as pd  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415

    if s in H.SETS:
        return H.answers(s)
    a = pd.read_parquet(Path.home() / f"kg/casmi/work/chain/ans_{s}.parquet")
    ko = H.allnb.Keys(H.ROOT / "keys" / "cache.sqlite").get(a.smiles)
    return {str(m): ko.get(x) for m, x in zip(a.molecule_id, a.smiles, strict=True) if ko.get(x)}


def main():
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415

    out_path = sys.argv[1]
    opt = dict(a.split("=", 1) for a in sys.argv[2:])
    tag = opt.get("TAG", "s531snap")
    res = {}
    for s in opt.get("SETS", "np2b2f,np3,nk2f,nkf,ev250").split(","):
        d = H.ROOT / "own" / f"{tag}@{s}"
        if not (d / "submission.csv").is_file():
            print(s, "missing", d, flush=True)
            continue
        ans = answers_of(s)
        mols = sorted(ans)
        files = sorted(d.glob("snap_c*.csv"), key=lambda p: int(p.stem.split("_c")[1])) + [d / "submission.csv"]
        res[s] = stage_rows([(f.stem, E.key_lists(f, mols)) for f in files], ans)
        print(s, len(mols), flush=True)
        for r in res[s]:
            print("   %-12s mrr %.4f top1 %4d in25 %4d | d %+.4f up %3s down %3s | top1 lost %3s won %3s" % (
                r["stage"], r["mrr"], r["top1"], r["in25"], r.get("d", 0.0), r.get("up", ""), r.get("down", ""),
                r.get("top1_lost", ""), r.get("top1_won", "")), flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
