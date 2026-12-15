"""12-12 H-P5IN stage 2 (PLAN.md): fg_big_e12 (FLARE, train only) re-orders the candidates that are not in neural_ours, inside their own slots.

  $PY exp/2026-12-12/p5in.py SCORES_DIR OUT.json tune | read W
DL-BoxII, cwd ~/casmi, PYTHONPATH as own3_s0.sh. Tests: tests/test_p5in.py."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tools"), str(Path(__file__).resolve().parent)]
import own3 as O  # noqa: E402

WS = (0.0, 0.1, 0.3, 0.6, 1.0, 2.0)


def inside(keys, at, score, w):
    """the candidates at positions `at` re-ordered among those positions by -log(1 + j) + w z(score); the others keep their places"""
    if len(at) < 2 or score is None or len(score) < len(keys):
        return list(keys)
    z = O.zscore([np.nan if score[i] is None else score[i] for i in at])
    o = np.argsort(-(-np.log1p(np.arange(len(at), dtype=float)) + w * z), kind="stable")
    new = list(keys)
    for p, j in zip(at, o, strict=True):
        new[p] = keys[at[j]]
    return new


def main():
    sys.path[:0] = ["src", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11"]
    import fuse2 as F2  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from neglib import half, read_lists, rr_of  # noqa: PLC0415
    from netlib import BOX, OWN, TAG, box_rows  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    S = json.loads((Path(sys.argv[1]) / f"{TAG}__fgbig.json").read_text())
    out, cmd = Path(sys.argv[2]), sys.argv[3]
    rows, ans = box_rows(), answers_of("ev250")
    data = {}
    for s in (*BOX, "ev250"):
        path = OWN / f"{TAG}@{s}" / "submission.csv"
        mols = sorted(ans) if s == "ev250" else [r[1] for r in rows if r[0] == s]
        L, K = read_lists(path), E.key_lists(path, mols)
        o = pd.read_parquet(OWN / f"s531snap@{s}" / "neural_ours.parquet", columns=["molecule_id", "smiles"])
        scored = {str(m): set(g) for m, g in o.groupby(o.molecule_id.astype(str)).smiles}
        for m in mols:
            assert len(K.get(m, [])) == len(L.get(m, [])), (s, m)
            data[(s, m)] = (K.get(m, []), [i for i, x in enumerate(L.get(m, [])) if scored.get(m) and x not in scored[m]], S[s].get(m))

    def lists(w):
        return {k: inside(*v, w) for k, v in data.items()}

    now = lists(0.0)
    part = [r for r in rows if half(r[3]) == (0 if cmd == "tune" else 1)]
    if cmd == "tune":
        c = {w: F2.compare(lists(w), now, part) for w in WS}
        top = max(v["diff"] for v in c.values())
        res = dict(tune={str(w): v for w, v in c.items()}, choice=next(w for w in WS if c[w]["diff"] >= top - 1e-12))
    else:
        new = lists(float(sys.argv[4]))
        e = paired([rr_of(new[("ev250", m)], ans[m]) for m in sorted(ans)], [rr_of(now[("ev250", m)], ans[m]) for m in sorted(ans)])
        h = F2.compare(new, now, part)
        res = dict(w=float(sys.argv[4]), hold=h, ev250=e, all_box=F2.compare(new, now, rows), first_moves=sum(new[k][:1] != now[k][:1] for k in now),
                   passed=bool(h["diff"] >= h["se"] and e["diff"] >= -e["se"]))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
