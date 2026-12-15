"""12-10 H-EXCL (PLAN.md): how often do two molecules of one set share the same rank-1 structure in a chain's final lists?

The hidden test's ~400 molecules are different structures, so one structure is the answer of at most one molecule. The chain
scores each molecule alone and never uses this. This counts the room for it (no rule is chosen here):
  - conflict groups: >= 2 molecules with the same rank-1 key; how many of them are right at rank 1, and at rank 2;
  - the gain of "one keeper per group, the others swap ranks 1 and 2" with the best keeper (oracle) and a random keeper (mean);
  - top-1 taken: molecules whose rank-1 key is another molecule's answer.
usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-10/excl_count.py OUT.json [TAGS=s531snap,n524snap] [SETS=np2b2f,np3,nk2f,nkf,ev250]
Tests: tests/test_excl_count.py."""

import json
import sys
from collections import defaultdict
from pathlib import Path

TOP = 25


def rr(keys, ans, top=TOP):
    k = keys[:top]
    return 1.0 / (k.index(ans) + 1) if ans in k else 0.0


def swapped(keys):
    return [keys[1], keys[0], *keys[2:]] if len(keys) >= 2 else list(keys)


def conflicts(lists, ans):
    """lists {mol: keys}, ans {mol: key} -> stats of rank-1 sharing (see the module text)."""
    by_top = defaultdict(list)
    for m, k in lists.items():
        if k:
            by_top[k[0]].append(m)
    groups = [sorted(ms) for ms in by_top.values() if len(ms) >= 2]
    n_in = sum(len(g) for g in groups)
    right1 = sum(1 for g in groups for m in g if ans.get(m) == lists[m][0])
    right2 = sum(1 for g in groups for m in g if len(lists[m]) > 1 and ans.get(m) == lists[m][1])
    oracle = rand = 0.0
    for g in groups:
        base = sum(rr(lists[m], ans.get(m)) for m in g)
        gains = []
        for keep in g:
            new = sum(rr(lists[m] if m == keep else swapped(lists[m]), ans.get(m)) for m in g)
            gains.append(new - base)
        oracle += max(gains)
        rand += sum(gains) / len(gains)
    answers = defaultdict(set)
    for m, a in ans.items():
        answers[a].add(m)
    taken = sum(1 for m, k in lists.items() if k and answers.get(k[0], set()) - {m} and ans.get(m) != k[0])
    n = len(lists)
    return dict(n=n, n_distinct_answers=len(set(ans[m] for m in lists if m in ans)), groups=len(groups),
                mols_in_groups=n_in, right_at_1=right1, right_at_2=right2,
                gain_oracle=oracle / n if n else 0.0, gain_random=rand / n if n else 0.0, top1_is_other_answer=taken,
                sizes=sorted((len(g) for g in groups), reverse=True)[:10])


def main():
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09"]
    import sameenv as E  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    out = Path(sys.argv[1])
    opt = dict(x.split("=", 1) for x in sys.argv[2:])
    tags = opt.get("TAGS", "s531snap,n524snap").split(",")
    sets = opt.get("SETS", "np2b2f,np3,nk2f,nkf,ev250").split(",")
    own = Path("/var/tmp/casmi_base/allnb/own")
    res = {}
    for t in tags:
        for s in sets:
            ans = answers_of(s)
            mols = sorted(ans)
            f = own / f"{t}@{s}/submission.csv"
            if not f.exists():
                print("missing", f, flush=True)
                continue
            lists = E.key_lists(f, mols)
            res[f"{t}@{s}"] = r = conflicts({m: lists.get(m, []) for m in mols}, ans)
            print(t, s, json.dumps(r), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
