"""12-09 H-BOTTLENECK (PLAN.md): where does the chain lose MRR on the four clean sets?

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/mrrloss.py OUT.json [CHAINS=s531snap,n523snap,n524snap] [SETS=np2b2f,np3,nk2f,nkf]
Per set and chain, from the final list (the metric's keys, first occurrence counts):
  MRR, recall@25 (answer anywhere in the list), acc@1, the coverage loss 1 - recall and the ranking loss recall - MRR;
  list lengths (short lists, < 25); wasted slots (a key seen earlier in the list, or no key = SMILES the metric cannot read);
  the MRR after dropping wasted slots (never lower: the answer can only move up);
  for every intermediate list the run left (snap_c*.csv, p5_*.csv, ...): how often it holds the answer when the final list does not,
  and the MRR after filling the final list's free slots (up to 25) with its candidates in its order (the final ranks are kept).
Tests: tests/test_mrrloss.py. (Not named bottleneck.py: pandas imports a package of that name.)"""

import json
import sys
from pathlib import Path

import numpy as np

TOP = 25


def first_rank(keys, ans):
    """1-based rank of the first occurrence of ans in keys (None when absent)."""
    for i, k in enumerate(keys):
        if k is not None and k == ans:
            return i + 1
    return None


def rr(keys, ans):
    r = first_rank(keys[:TOP], ans)
    return 0.0 if r is None else 1.0 / r


def tidy(keys):
    """Drop wasted slots: keys seen earlier and None (a SMILES the metric cannot key)."""
    seen, out = set(), []
    for k in keys:
        if k is None or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def fill(keys, extra, top=TOP):
    """Keep keys (tidied) and add the candidates of extra that are not there yet, in extra's order, up to top."""
    out = tidy(keys)[:top]
    seen = set(out)
    for k in extra:
        if len(out) >= top:
            break
        if k is not None and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def boot_se(x, n=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    return float(x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1).std(ddof=1))


def describe(lists, answers):
    """Return the decomposition of one chain on one set. lists {mol: keys}, answers {mol: key}."""
    mols = [m for m in answers if m in lists]
    base = np.array([rr(lists[m], answers[m]) for m in mols])
    inlist = np.array([first_rank(lists[m][:TOP], answers[m]) is not None for m in mols])
    top1 = np.array([first_rank(lists[m][:1], answers[m]) is not None for m in mols])
    lens = np.array([len(lists[m][:TOP]) for m in mols])
    wasted = np.array([len(lists[m][:TOP]) - len(tidy(lists[m][:TOP])) for m in mols])
    tid = np.array([rr(tidy(lists[m]), answers[m]) for m in mols])
    n = max(len(mols), 1)
    return dict(n=len(mols), mrr=float(base.mean()) if len(mols) else 0.0, recall=float(inlist.mean()) if len(mols) else 0.0,
                acc1=float(top1.mean()) if len(mols) else 0.0, coverage_loss=float(1 - inlist.mean()) if len(mols) else 0.0,
                ranking_loss=float(inlist.mean() - base.mean()) if len(mols) else 0.0,
                mean_len=float(lens.mean()) if len(mols) else 0.0, short=int((lens < TOP).sum()), short_share=float((lens < TOP).sum() / n),
                len_le5=int((lens <= 5).sum()), lists_with_waste=int((wasted > 0).sum()), wasted_slots=int(wasted.sum()),
                tidy_gain=float((tid - base).mean()) if len(mols) else 0.0, tidy_se=boot_se(tid - base), tidy_up=int((tid > base).sum()),
                tidy_down=int((tid < base).sum()),
                rank_hist={str(k): int(v) for k, v in zip(*np.unique([first_rank(lists[m][:TOP], answers[m]) or 0 for m in mols],
                                                                       return_counts=True))})


def fill_gain(lists, other, answers):
    """Gain of filling the free slots of lists with other's candidates; how often other holds an answer the list misses."""
    mols = [m for m in answers if m in lists]
    base = np.array([rr(lists[m], answers[m]) for m in mols])
    new = np.array([rr(fill(lists[m], other.get(m, [])), answers[m]) for m in mols])
    rescue = sum(first_rank(lists[m][:TOP], answers[m]) is None and first_rank(other.get(m, [])[:TOP], answers[m]) is not None
                 for m in mols)
    return dict(gain=float((new - base).mean()) if len(mols) else 0.0, se=boot_se(new - base), up=int((new > base).sum()),
                down=int((new < base).sum()), other_has_missed_answer=int(rescue))


def main():
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415

    out_path = Path(sys.argv[1])
    opt = dict(a.split("=", 1) for a in sys.argv[2:])
    chains = opt.get("CHAINS", "s531snap,n523snap,n524snap").split(",")
    sets = opt.get("SETS", "np2b2f,np3,nk2f,nkf").split(",")
    res = {}
    for s in sets:
        ans = H.answers(s)
        mols = sorted(ans)
        res[s] = {}
        for c in chains:
            path = Path(E.sources(s)[c])
            lists = E.key_lists(path, mols)
            d = describe(lists, ans)
            d["fills"] = {}
            for f in sorted(path.parent.glob("*.csv")):
                if f.name == path.name:
                    continue
                try:
                    other = E.key_lists(f, mols)
                except Exception as e:  # noqa: BLE001 (an odd file is skipped)
                    d["fills"][f.name] = dict(error=repr(e)[:100])
                    continue
                d["fills"][f.name] = fill_gain(lists, other, ans) | dict(recall=describe(other, ans)["recall"])
            for c2 in chains:
                if c2 != c:
                    d["fills"]["chain:" + c2] = fill_gain(lists, E.key_lists(Path(E.sources(s)[c2]), mols), ans)
            res[s][c] = d
            print(s, c, json.dumps({k: d[k] for k in ("n", "mrr", "recall", "acc1", "ranking_loss", "coverage_loss", "mean_len",
                                                       "short", "lists_with_waste", "tidy_gain")}), flush=True)
            best = sorted(((v.get("gain", 0), k) for k, v in d["fills"].items()), reverse=True)[:3]
            print("   best fills:", best, flush=True)
    out_path.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
