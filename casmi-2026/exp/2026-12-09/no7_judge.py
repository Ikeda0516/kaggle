"""12-09 H-NO7 (PLAN.md): the chain with Stage 7 inert (s531no7) against s531snap, by the registered rule as amended at 21:58.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/no7_judge.py OUT.json [A=s531no7] [B=s531snap]
(1) primary: the v4 difference A - B over the four box sets WITHOUT np3's MULTIPLEX-SYNTHESIS answers (Stage 7's Source A is 98 %
    MULTIPLEX spectra, so those molecules are an artifact for this stage), all molecules (a fixed change, nothing tuned); with the
    MULTIPLEX molecules as a report-only line; (2) ev250: the mean difference with its SE (class 1, Enveda timsTOF).
Pass: (1) d >= SE and (2) d_ev250 >= -SE. Tests: tests/test_no7_judge.py."""

import json
import sys
from pathlib import Path

import numpy as np


def verdict(box, ev):
    """box, ev: {'diff', 'se'} -> (ok1, ok2, passed)."""
    ok1 = box["diff"] >= box["se"]
    ok2 = ev["diff"] >= -ev["se"]
    return bool(ok1), bool(ok2), bool(ok1 and ok2)


def paired(rr_a, rr_b):
    d = np.asarray(rr_a, float) - np.asarray(rr_b, float)
    return dict(n=len(d), diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"),
                better=int((d > 0).sum()), worse=int((d < 0).sum()))


def drop_multiplex(rows, multiplex):
    """rows (set, mol, group, key); multiplex: {mol: bool} of np3."""
    return [r for r in rows if not (r[0] == "np3" and multiplex.get(r[1], False))]


def main():
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import pandas as pd  # noqa: PLC0415

    import fuse2 as F2  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from stagewise import answers_of, rr_vec  # noqa: PLC0415

    out = Path(sys.argv[1])
    opt = dict(x.split("=", 1) for x in sys.argv[2:])
    a, b = opt.get("A", "s531no7"), opt.get("B", "s531snap")
    rows, lists = V.load([a, b])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    mp = dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True))
    clean = drop_multiplex(rows, mp)
    res = dict(pair=[a, b], n_rows=len(rows), n_clean=len(clean),
               box_clean=F2.compare(lists[a], lists[b], clean),
               box_all_report=F2.compare(lists[a], lists[b], rows),
               first_moves_clean=V.first_moves(lists[a], lists[b], clean))
    ans = answers_of("ev250")
    mols = sorted(ans)
    own = Path("/var/tmp/casmi_base/allnb/own")
    la = E.key_lists(own / f"{a}@ev250/submission.csv", mols)
    lb = E.key_lists(own / f"{b}@ev250/submission.csv", mols)
    res["ev250"] = paired(rr_vec(la, ans, mols), rr_vec(lb, ans, mols))
    box = dict(diff=res["box_clean"]["diff"], se=res["box_clean"]["se"])
    ok1, ok2, passed = verdict(box, res["ev250"])
    res["rule"] = dict(box_clean_d_ge_se=ok1, ev250_d_ge_minus_se=ok2, passed=passed)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
