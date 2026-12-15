"""H-SAMEENV5 (PLAN.md 12-08): what one cell did to the lists of a set (read only).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04):
    python exp/2026-12-08/swapcount.py TAG SET BEFORE AFTER

BEFORE and AFTER name two lists of own/TAG@SET without .csv (snapshots of
exp/2026-12-05/snapnb.py such as snap_c39 and snap_c41, or submission).
Counts the molecules whose rank 1 changed and, among them, how often the
new or the old rank 1 is the answer, and the mean change of the
reciprocal rank over all molecules of the set (both halves). The files
are untrusted outputs of a public notebook: they are read by the
screening's child process (exp/2026-12-04/sameenv.key_lists). Report only.
Tests: tests/test_swapcount.py.
"""

import json
import sys

TOP = 25


def rr(keys, ans):
    """Return the reciprocal rank of ans in the top 25 of keys."""
    top = list(keys)[:TOP]
    return 1.0 / (1 + top.index(ans)) if ans in top else 0.0


def count(before, after, answers):
    """Return the counts of the rank-1 changes between two list sets."""
    out = dict(n=0, changed=0, new_right=0, old_right=0, neither=0,
               gain=0.0, new_right_mols=[], old_right_mols=[])
    for m, a in answers.items():
        b, c = list(before.get(m, [])), list(after.get(m, []))
        out["n"] += 1
        out["gain"] += rr(c, a) - rr(b, a)
        if b[:1] != c[:1]:
            out["changed"] += 1
            if c[:1] == [a]:
                out["new_right"] += 1
                out["new_right_mols"].append(m)
            elif b[:1] == [a]:
                out["old_right"] += 1
                out["old_right_mols"].append(m)
            else:
                out["neither"] += 1
    out["gain"] = out["gain"] / out["n"] if out["n"] else 0.0
    return out


def main(argv):
    tag, s, before, after = argv[1:5]
    import allnb_hold as H
    import sameenv as E

    ans = H.answers(s)
    mols = sorted(ans)
    d = E.OWN / f"{tag}@{s}"
    lists = [E.key_lists(d / f"{x}.csv", mols) for x in (before, after)]
    res = count(lists[0], lists[1], ans)
    res["gain"] = round(res["gain"], 5)
    print(json.dumps(dict(tag=tag, set=s, before=before, after=after, **res)))


if __name__ == "__main__":
    main(sys.argv)
