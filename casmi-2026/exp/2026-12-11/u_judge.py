"""12-11 H-NO7U (PLAN.md): compare two box runs on an unfiltered set (exp/2026-12-11/box_u.py), np3 MULTIPLEX out.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11):
    python exp/2026-12-11/u_judge.py OUT.json A=s531neonno7 B=s531neon [SET=np3u] [BASE_SET=np3]
d = A - B (paired by molecule, mean and SE), each run's MRR, and how often rank 1 differs and who is right then.
Tests: tests/test_box_u.py."""

import json
import sys
from pathlib import Path


def clean_ids(ans, multiplex):
    return sorted(m for m in ans if not multiplex.get(m, False))


def first_moves(la, lb, ans, mols):
    out = dict(changed=0, a_right=0, b_right=0)
    for m in mols:
        a = la.get(m, [])[:1]
        b = lb.get(m, [])[:1]
        if a == b:
            continue
        out["changed"] += 1
        out["a_right"] += int(bool(a) and a[0] == ans[m])
        out["b_right"] += int(bool(b) and b[0] == ans[m])
    return out


def main():
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415
    from stagewise import rr_vec  # noqa: PLC0415

    out = Path(sys.argv[1])
    opt = dict(x.split("=", 1) for x in sys.argv[2:])
    a, b, s, base = opt.get("A", "s531neonno7"), opt.get("B", "s531neon"), opt.get("SET", "np3u"), opt.get("BASE_SET", "np3")
    ans = H.answers(base)
    a3 = pd.read_parquet(Path.home() / f"kg/casmi/work/chain/{H.allnb.SETS[base][0]}.parquet")
    mp = dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)) if "multiplex" in a3 else {}
    mols = clean_ids(ans, mp)
    own = Path("/var/tmp/casmi_base/allnb/own")
    la = E.key_lists(own / f"{a}@{s}/submission.csv", mols)
    lb = E.key_lists(own / f"{b}@{s}/submission.csv", mols)
    ra, rb = rr_vec(la, ans, mols), rr_vec(lb, ans, mols)
    res = dict(pair=[a, b], set=s, n=len(mols), mrr_a=float(np.mean(ra)), mrr_b=float(np.mean(rb)), d=paired(ra, rb),
               first_moves=first_moves(la, lb, ans, mols))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
