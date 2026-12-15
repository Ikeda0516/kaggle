"""12-07 (R-065, Discussion 764763): can Trust CV see what P5 is for?

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools):
    python exp/2026-12-07/p5src.py OUT.json [TAG]      (TAG default n523snap)

P5 inserts generated candidates (no library / pool entry) on ranks 3-25;
tools/p5drop removes them. For each v4 set: the molecules whose answer is
among the candidates P5 inserted (in TAG's list, gone from TAGP5's list),
their ranks, and the molecules whose answer is not in TAG's 25 at all.
Also the share of list slots P5 holds. Untrusted lists become keys through
the screening's child (sameenv.key_lists). Reading only, no choice.
"""

import json
import sys
from pathlib import Path

sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04"]


def main():
    import allnb_hold as H
    import sameenv as E

    out, tag = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "n523snap")
    res = {}
    for s in H.SETS:
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        src = E.sources(s)
        raw = E.key_lists(src[tag], mols)
        p5 = E.key_lists(src[tag + "P5"], mols)
        hit_p5, ranks, miss, slots, total = [], [], 0, 0, 0
        by_grp = {}
        for m in mols:
            L = [k for k in raw.get(m, [])[:25]]
            D = set(L) - set(p5.get(m, [])[:25])
            slots += len(D)
            total += len(L)
            a = ans[m]
            g = by_grp.setdefault(grp[m], dict(n=0, answer_is_p5=0, answer_absent=0))
            g["n"] += 1
            if a in D:
                hit_p5.append(m)
                ranks.append(L.index(a) + 1)
                g["answer_is_p5"] += 1
            elif a not in L and a not in p5.get(m, [])[:25]:
                miss += 1
                g["answer_absent"] += 1
        res[s] = dict(n=len(mols), answer_is_p5=len(hit_p5), ranks=sorted(ranks),
                      answer_absent_both=miss, p5_slot_share=round(slots / max(total, 1), 4),
                      groups=by_grp)
        print(s, json.dumps({k: v for k, v in res[s].items() if k != "groups"}), by_grp, flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
