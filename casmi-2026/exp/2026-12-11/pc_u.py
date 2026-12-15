"""12-11 H-PCU (PLAN.md): the point-cloud rerank as adopted (pciso_ctl, w 2) read on an unfiltered set (np3u: class 1 found
through libraries that train does not hold; exp/2026-12-11/box_u.py).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11):
    python exp/2026-12-11/pc_u.py OUT.json [CHAINS=s531neon] [SET=np3u] [BASE_SET=np3] [DEV=cuda]
Runs exp/2026-12-09/pc_cv.py score on the set (its own tune/hold choice is ignored here), then reads d at w 2 for each chain on the
set's molecules without np3's MULTIPLEX: mean, SE, up/down, lists whose rank 1 moved. Rule: d >= -SE. Tests: tests/test_pc_u.py."""

import json
import math
import sys
from pathlib import Path

ARM, W = "pciso_ctl", 2.0


def read_u(rows, chain, arm, w, multiplex):
    x = rows[(rows.chain == chain) & (rows.arm == arm)]
    x = x[~x.mol.map(lambda m: bool(multiplex.get(m, False)))]
    d = x[f"d_{w}"].astype(float)
    n = len(d)
    return dict(n=n, d=float(d.mean()) if n else 0.0, se=float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
                up=int((d > 0).sum()), down=int((d < 0).sum()), first_moves=int(x[f"move_{w}"].astype(bool).sum()))


def verdict(r):
    return bool(r["d"] >= -r["se"])


def main():
    import pandas as pd  # noqa: PLC0415

    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11"]
    from casmi import allnb  # noqa: PLC0415

    import box_u  # noqa: PLC0415

    out = sys.argv[1]
    opt = dict(x.split("=", 1) for x in sys.argv[2:])
    chains, s, base = opt.get("CHAINS", "s531neon"), opt.get("SET", "np3u"), opt.get("BASE_SET", "np3")
    box_u.register(s, allnb.SETS[base][0], allnb.SETS, allnb.HOURS)
    import pc_cv  # noqa: PLC0415

    sys.argv = ["pc_cv.py", "score", out + ".pc_cv.json", f"TAGS={ARM}", f"CHAINS={chains}", f"SETS={s}",
                f"DEV={opt.get('DEV', 'cuda')}"]
    rc = pc_cv.main()
    if rc:
        return rc
    rows = pd.read_parquet(out + ".pc_cv.json.rows.parquet")
    a3 = pd.read_parquet(Path.home() / f"kg/casmi/work/chain/{allnb.SETS[base][0]}.parquet")
    mp = dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True)) if "multiplex" in a3 else {}
    res = {c: read_u(rows, c, ARM, W, mp) for c in chains.split(",")}
    for r in res.values():
        r["pass"] = verdict(r)
    Path(out).write_text(json.dumps(dict(set=s, arm=ARM, w=W, chains=res), indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
