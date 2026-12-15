"""12-08 H-MULTIFAM box check (PLAN.md): the notebook cell's lists in the box (own/n523mf@SET, exp/2026-12-08/box_mf.py) against the
CV run's lists (multifam.py --p5 --save-lists: ens_p5) on the hold half, and against n523snap (varfuse's v4 comparison).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04): python exp/2026-12-08/mfcmp.py LISTS.json OUT.json"""

import json
import sys
from pathlib import Path

sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04"]


def main():
    import fuse2 as F2
    import varfuse as VF
    from casmi.lab import chem
    cv = json.load(open(sys.argv[1]))
    rows, lists = VF.load(["n523mf", "n523snap"])
    hold = [r for r in rows if chem.half(r[3]) == 1]
    same1 = same25 = n = 0
    per = {}
    for s, m, _, _ in hold:
        a = lists["n523mf"].get((s, m), [])
        b = cv["ens_p5"].get(f"{s}|{m}")
        if b is None:
            continue
        n += 1
        a1 = [k for k in a if k]
        b1 = [k for k in b if k]
        f = bool(a1 and b1 and a1[0] == b1[0])
        same1 += f
        same25 += list(dict.fromkeys(a1))[:25] == list(dict.fromkeys(b1))[:25]
        per.setdefault(s, [0, 0])
        per[s][0] += f
        per[s][1] += 1
    c = F2.compare(lists["n523mf"], lists["n523snap"], hold)
    res = dict(hold=len(hold), compared=n, first_same=same1, first_same_frac=round(same1 / max(n, 1), 4), top25_same=same25,
               per_set_first_same=per, vs_n523snap=c, first_moves=VF.first_moves(lists["n523mf"], lists["n523snap"], hold))
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "vs_n523snap"}))
    print("vs n523snap %+.4f ± %.4f better %d worse %d" % (c["diff"], c["se"], c["better"], c["worse"]),
          {s: "%+.4f(%+.1f)" % (v["diff"], v["diff"] / max(v["se"], 1e-9)) for s, v in c["sets"].items()})


if __name__ == "__main__":
    main()
