"""H-NET3C (PLAN.md 12-11 14:45): the Kaggle cell (tools/netprop_cell.py) on one chain's box lists, fixed rule, no tuning.

  $PY exp/2026-12-11/netprop_chain.py OUT.json [TAG=n524snap]      (DL-BoxII)
Box sets: the set's own filtered libraries; ev250x / ev250xx: the full libraries with the Enveda train libraries dropped.
"""
import json
import sys
import tempfile
from pathlib import Path

import netprop_cell as C
from neglib import EV_DROP, GN, MB, SUFFIX, half, rr_of

BASE = Path("/var/tmp/casmi_base")
OWN = BASE / "allnb" / "own"
BOX = ("np2b2f", "np3", "nk2f", "nkf")


def libs_of(s):
    suf = SUFFIX.get(s, {})
    comp = "ev250" if s.startswith("ev250") else s
    # 12-11 15:14: the notebook's libraries only (no extlib: attaching it would change the chain's Stage 7)
    return dict(train=BASE / "in" / f"{comp}_comp" / "train.parquet",
                mb=BASE / "in" / (MB + suf.get(MB, "")) / "spectra.parquet",
                gnps=BASE / "in" / (GN + suf.get(GN, "")))


def main():
    import pandas as pd  # noqa: PLC0415

    import fuse2 as F2  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from no7_judge import drop_multiplex, paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    out_path = Path(sys.argv[1])
    tag = dict(a.split("=", 1) for a in sys.argv[2:]).get("TAG", "n524snap")
    rows, lists = V.load([tag])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    rows = drop_multiplex(rows, dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)))
    base = {(r[0], r[1]): lists[tag][(r[0], r[1])] for r in rows}
    new, info = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for s in BOX:
            mols = [r[1] for r in rows if r[0] == s]
            out = Path(tmp) / f"{s}.csv"
            info[s] = C.run(E.sources(s)[tag], BASE / "in" / f"{s}_comp" / "test.parquet", libs_of(s), out, mols=mols)
            got = E.key_lists(out, mols)
            new |= {(s, m): got.get(m, []) for m in mols}
            print(s, info[s], flush=True)
        ans = answers_of("ev250")
        mols = sorted(ans)
        path = OWN / f"{tag}@ev250" / "submission.csv"
        ev_base = E.key_lists(path, mols)
        evs = {}
        for name, drop in EV_DROP.items():
            out = Path(tmp) / f"{name}.csv"
            info[name] = C.run(path, BASE / "in" / "ev250_comp" / "test.parquet", libs_of(name), out, mols=mols, drop=drop)
            got = E.key_lists(out, mols)
            evs[name] = paired([rr_of(got.get(m, []), ans[m]) for m in mols], [rr_of(ev_base.get(m, []), ans[m]) for m in mols])
            evs[name]["first_moves"] = sum(1 for m in mols if (got.get(m) or [None])[0] != (ev_base.get(m) or [None])[0])
            print(name, info[name], evs[name], flush=True)
    tune = [r for r in rows if half(r[3]) == 0]
    hold = [r for r in rows if half(r[3]) == 1]
    res = dict(tag=tag, info=info, all_box=F2.compare(new, base, rows), tune=F2.compare(new, base, tune),
               hold=F2.compare(new, base, hold), **evs)
    res["rule"] = dict(all_box_d_ge_0=res["all_box"]["diff"] >= 0,
                       ev250_ok=all(evs[n]["diff"] >= -evs[n]["se"] for n in EV_DROP))
    res["rule"]["passed"] = res["rule"]["all_box_d_ge_0"] and res["rule"]["ev250_ok"]
    out_path.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(dict(all_box=res["all_box"], hold=res["hold"], rule=res["rule"]), default=str), flush=True)


if __name__ == "__main__":
    main()
