"""12-12 H-OWN3 (PLAN.md): the own scorers (tools/own3.py) on a chain's box lists, then the registered choice and reading.

  $PY exp/2026-12-12/own3_box.py score OUTDIR TAG=s531neontunepc NAME=DIR ...       GPU; one json per scorer: {set: {mol: [score per position]}}
  $PY exp/2026-12-12/own3_box.py tune OUTDIR OUT.json TAG=... ARM=name+name ...     tune half only: every arm's w grid, singles as a report
  $PY exp/2026-12-12/own3_box.py read OUTDIR OUT.json TAG=... ARM=... W=...         hold and ev250, once, for the one chosen arm
  $PY exp/2026-12-12/own3_box.py write OUTDIR NEWTAG TAG=... ARM=... W=...          own/NEWTAG@set/submission.csv (for netprop_chain.py)
DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11. Tests: tests/test_own3_box.py."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools")]
import own3 as O  # noqa: E402

BASE = Path("/var/tmp/casmi_base")
OWN = BASE / "allnb" / "own"
BOX = ("np2b2f", "np3", "nk2f", "nkf")
SETS = (*BOX, "ev250")
WS = (0.0, 0.1, 0.2, 0.31, 0.45, 0.6, 0.8, 1.0)
TOP = 25


def read_csv(path):
    csv.field_size_limit(1 << 24)
    with open(path, newline="", encoding="utf-8") as f:
        r = list(csv.reader(f))
    return r[0], [(x[0], x[1]) for x in r[1:]]


def pick(tune):
    """tune: {(arm, w): value} -> the best; a tie goes to the smaller w, then to the arm named first"""
    best = max(tune.values())
    return min((k for k, v in tune.items() if v >= best - 1e-12), key=lambda k: k[1])


def verdict(hold, ev):
    a, b = hold["diff"] >= hold["se"], ev["diff"] >= -ev["se"]
    return dict(hold_d_ge_se=bool(a), ev250_d_ge_minus_se=bool(b), passed=bool(a and b))


def permute(keys, cols, w):
    """keys per position, one score vector per scorer -> keys in the new order (positions past the scores stay)"""
    n = min(len(keys), TOP)
    cols = [np.array([np.nan if v is None else v for v in c], float)[:n] for c in cols]
    if n < 3 or not cols or any(len(c) != n for c in cols):
        return list(keys)
    return [keys[i] for i in O.order(O.signal(cols), w)] + list(keys[n:])


def score(outdir, tag, models):
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bits = np.load(Path.home() / "kg/casmi/work/pool/fp_bits.npy")
    outdir.mkdir(parents=True, exist_ok=True)
    todo = {n: d for n, d in models.items() if not (outdir / f"{tag}__{n}.json").exists()}
    res = {n: {} for n in todo}
    for s in SETS:
        lists = {m: t.split(";")[:TOP] for m, t in read_csv(OWN / f"{tag}@{s}" / "submission.csv")[1]}
        test = pd.read_parquet(BASE / "in" / f"{s}_comp" / "test.parquet")
        got = O.score_all(todo, lists, test, bits, dev, procs=14)
        for n, g in got.items():
            res[n][s] = {m: [None if not np.isfinite(v) else round(float(v), 5) for v in x] for m, x in g.items()}
            print(s, n, "lists", len(lists), "scored", len(g), "missing positions", sum(v is None for x in res[n][s].values() for v in x), flush=True)
    for n, r in res.items():
        (outdir / f"{tag}__{n}.json").write_text(json.dumps(r))


def load_rows(tag):
    import pandas as pd  # noqa: PLC0415

    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from no7_judge import drop_multiplex  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    rows, lists = V.load([tag])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    rows = drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))
    ans = answers_of("ev250")
    ev = E.key_lists(OWN / f"{tag}@ev250" / "submission.csv", sorted(ans))
    return rows, lists[tag], ans, ev


def scores_of(outdir, tag, names):
    return {n: json.loads((outdir / f"{tag}__{n}.json").read_text()) for n in names}


def apply(lists, S, names, w):
    """lists {(set, mol): keys} -> the re-ordered lists of one arm"""
    return {(s, m): permute(k, [S[n][s][m] for n in names if m in S[n].get(s, {})], w) for (s, m), k in lists.items()}


def hard_pairs(rows, lists, S, n):
    """among positions 2.. : how often scorer n puts the answer above a candidate that the list puts above it (and the easy side)"""
    h = [0, 0, 0, 0]
    for s, m, _, a in rows:
        k, v = lists[(s, m)][:TOP], S[n].get(s, {}).get(m)
        if v is None or a not in k:
            continue
        p = k.index(a)
        if p >= len(v) or v[p] is None:
            continue
        for i in range(min(len(k), len(v))):
            if i == p or v[i] is None or k[i] == a:
                continue
            j = 0 if i < p else 2
            h[j] += v[p] > v[i]
            h[j + 1] += 1
    return dict(answer_below=round(h[0] / max(h[1], 1), 3), n_below=h[1], answer_above=round(h[2] / max(h[3], 1), 3), n_above=h[3])


def main():
    sys.path[:0] = ["src", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11"]
    cmd, outdir = sys.argv[1], Path(sys.argv[2])
    opt = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
    tag = opt.pop("TAG", "s531neontunepc")
    if cmd == "score":
        return score(outdir, tag, {k: str(Path(v).expanduser()) for k, v in opt.items()})
    if cmd == "write":
        names, w, new = opt["ARM"].split("+"), float(opt["W"]), sys.argv[3]
        S = scores_of(outdir, tag, names)
        for s in SETS:
            head, body = read_csv(OWN / f"{tag}@{s}" / "submission.csv")
            d = OWN / f"{new}@{s}"
            d.mkdir(exist_ok=False)
            with open(d / "submission.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f, lineterminator="\n")
                wr.writerow(head)
                wr.writerows((m, ";".join(permute(t.split(";"), [S[n][s][m] for n in names if m in S[n][s]], w))) for m, t in body)
        return print("wrote", new)

    import fuse2 as F2  # noqa: PLC0415
    from isdb_cv import half  # noqa: PLC0415
    from neglib import rr_of  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415

    out = Path(sys.argv[3])
    rows, lists, ans, ev = load_rows(tag)
    tune, hold = [r for r in rows if half(r[3]) == 0], [r for r in rows if half(r[3]) == 1]
    if cmd == "tune":
        arms = {k: v.split("+") for k, v in opt.items()}
        names = sorted({n for v in arms.values() for n in v})
        S = scores_of(outdir, tag, names)
        grid, rep = {}, {}
        for a, ns in {**arms, **{f"single:{n}": [n] for n in names}}.items():
            vals = {w: F2.compare(apply(lists, S, ns, w), lists, tune) for w in WS}
            rep[a] = {str(w): (c["diff"], c["se"], c["better"], c["worse"], {s: x["diff"] for s, x in c["sets"].items()}) for w, c in vals.items()}
            if a in arms:
                grid |= {(a, w): c["diff"] for w, c in vals.items()}
        a, w = pick(grid)
        res = dict(tag=tag, n_tune=len(tune), n_hold=len(hold), arms=arms, tune=rep, pairs_tune={n: hard_pairs(tune, lists, S, n) for n in names},
                   choice=dict(arm=a, members="+".join(arms[a]), w=w))
    elif cmd == "read":
        ns, w = opt["ARM"].split("+"), float(opt["W"])
        S = scores_of(outdir, tag, ns)
        new = apply(lists, S, ns, w)
        nev = {m: permute(k, [S[n]["ev250"][m] for n in ns if m in S[n]["ev250"]], w) for m, k in ev.items()}
        mols = sorted(ans)
        e = paired([rr_of(nev.get(m, []), ans[m]) for m in mols], [rr_of(ev.get(m, []), ans[m]) for m in mols])
        h = F2.compare(new, lists, hold)
        res = dict(tag=tag, arm="+".join(ns), w=w, hold=h, ev250=e, rule=verdict(h, e), all_box_report=F2.compare(new, lists, rows),
                   first_moves=sum(new[k][:1] != lists[k][:1] for k in lists))
    else:
        sys.exit(f"unknown command {cmd}")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return None


if __name__ == "__main__":
    main()
