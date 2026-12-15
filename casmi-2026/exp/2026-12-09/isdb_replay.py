"""12-09 H-ISDB (PLAN.md): replay the notebook cell (tools/isdb_post.run) on the box's lists of the four clean sets.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/isdb_replay.py OUT.json [CHAIN=s531snap] [W=8] [SETS=np2b2f,np3,nk2f,nkf]
Each set's submission (own/CHAIN@SET/submission.csv, untrusted output: only copied and parsed) goes through the cell's run() in a
scratch folder with the set's test.parquet and the ISDB file; before and after are scored with the metric's keys (sameenv.key_lists)
against the set's answers, split by the CV's halves. The CV's numbers (exp/2026-12-09/isdb_cv.py) must come back.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    """Replay and write the report."""
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09"]
    import allnb_hold as H  # noqa: PLC0415
    import isdb_cv as C  # noqa: PLC0415
    import isdb_post as P  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from extlib_sim import IN, rr  # noqa: PLC0415

    out_path = Path(sys.argv[1])
    opt = dict(a.split("=", 1) for a in sys.argv[2:])
    chain, w = opt.get("CHAIN", "s531snap"), float(opt.get("W", "8"))
    sets = opt.get("SETS", "np2b2f,np3,nk2f,nkf").split(",")
    res, allrows = {}, []
    with tempfile.TemporaryDirectory(dir="/var/tmp") as t:
        inp, work = Path(t) / "input", Path(t) / "working"
        (inp / "isdb").mkdir(parents=True)
        (inp / "comp").mkdir()
        shutil.copy(C.ISDB, inp / "isdb" / "isdb_spectra.parquet")
        for s in sets:
            if work.exists():
                shutil.rmtree(work)
            work.mkdir()
            shutil.copy(IN / f"{s}_comp/test.parquet", inp / "comp" / "test.parquet")
            src = E.sources(s)[chain]
            shutil.copy(src, work / "submission.csv")
            msg = P.run(str(work), str(inp), w=w)
            ans = H.answers(s)
            test = pd.read_parquet(inp / "comp" / "test.parquet", columns=["molecule_id"])
            mols = sorted(set(test.molecule_id.astype(str)) & set(ans))
            old = E.key_lists(work / "submission_before_post.csv", mols)
            new = E.key_lists(work / "submission.csv", mols)
            d = [dict(set=s, mol=m, half=C.half(ans[m]), d=rr(new.get(m) or [], ans[m]) - rr(old.get(m) or [], ans[m]),
                      first=(new.get(m) or [None])[:1] != (old.get(m) or [None])[:1]) for m in mols]
            allrows += d
            x = pd.DataFrame(d)
            res[s] = dict(status=msg, molecules=len(mols), d=float(x.d.mean()), first_changed=int(x["first"].sum()),
                          hold=C.summarise(x[x.half == 1].d), tune=C.summarise(x[x.half == 0].d))
            print(s, json.dumps(res[s]), flush=True)
    x = pd.DataFrame(allrows)
    res["pooled"] = dict(hold=C.summarise(x[x.half == 1].d), tune=C.summarise(x[x.half == 0].d),
                         all=C.summarise(x.d), first_changed=int(x["first"].sum()), chain=chain, w=w)
    print("pooled", json.dumps(res["pooled"]), flush=True)
    out_path.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
