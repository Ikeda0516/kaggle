"""12-12 H-NET4: the Kaggle cell (tools/netlib_cell.py) on the box inputs against the lists that were judged (exp/2026-12-12/netlib.py), and on
another chain's lists (TAG=n524neon) the registered re-check against plain netprop (all boxes d >= 0, ev250x / xx d >= -SE).
  $PY exp/2026-12-12/netlib_parity.py OUTDIR OUT.json [TAG=...]      DL-BoxII, PYTHONPATH as own3_s0.sh"""

import json
import sys
import tempfile
from pathlib import Path


def main():
    sys.path[:0] = ["tools", "exp/2026-12-12"]
    import fuse2 as F2  # noqa: PLC0415
    import netlib as N  # noqa: PLC0415
    import netlib_cell as L  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from neglib import EV_DROP, rr_of  # noqa: PLC0415
    from netprop_chain import libs_of  # noqa: PLC0415
    from no7_judge import paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    outdir, out = Path(sys.argv[1]), Path(sys.argv[2])
    tag = dict(a.split("=", 1) for a in sys.argv[3:]).get("TAG", N.TAG)
    rows, ans, res, new, old = N.box_rows(), answers_of("ev250"), dict(tag=tag), {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for s in (*N.BOX, *N.EVS):
            comp = "ev250" if s.startswith("ev250") else s
            mols = sorted(ans) if comp == "ev250" else [r[1] for r in rows if r[0] == s]
            path, test, drop = N.OWN / f"{tag}@{comp}" / "submission.csv", N.BASE / "in" / f"{comp}_comp" / "test.parquet", EV_DROP.get(s, ())
            f, g = Path(tmp) / f"{s}.csv", Path(tmp) / f"{s}_old.csv"
            info = L.run(path, test, libs_of(s), f, mols=mols, drop=drop)
            L.run(path, test, libs_of(s), g, mols=mols, drop=drop, late=True)
            a, b = E.key_lists(f, mols), E.key_lists(g, mols)
            if tag == N.TAG:
                S = N.Set(s, outdir, mols)
                want = S.run(None, (0.8, 1.0, False, False))
                info["differ_from_the_judged_lists"] = [m for m in mols if a.get(m, []) != want[m]]
                info["plain_differs"] = [m for m in mols if b.get(m, []) != S.run()[m]] if len(mols) < 300 else "not checked"
            if comp == "ev250":
                res[s] = paired([rr_of(a.get(m, []), ans[m]) for m in mols], [rr_of(b.get(m, []), ans[m]) for m in mols])
            else:
                new |= {(s, m): a.get(m, []) for m in mols}
                old |= {(s, m): b.get(m, []) for m in mols}
            res[f"info_{s}"] = info
            print(s, info, flush=True)
    res["all_box"] = F2.compare(new, old, rows)
    res["rule"] = dict(all_box=bool(res["all_box"]["diff"] >= 0), ev=all(bool(res[e]["diff"] >= -res[e]["se"]) for e in N.EVS))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("tag", "all_box", "rule", *N.EVS)}))


if __name__ == "__main__":
    main()
