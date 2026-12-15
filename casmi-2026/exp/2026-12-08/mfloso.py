"""12-08 H-MFLOSO (PLAN.md): pool the four leave-one-set-out runs of exp/2026-12-08/multifam.py (--loso=SET --p5 --save-lists).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04): python exp/2026-12-08/mfloso.py OUT.json L1.json L2.json ...
Each L*.json is one run's --save-lists file (keys "set|molecule" of that set's molecules). The lists are merged and judged once on
every molecule with fuse2.compare (v4 weights, bootstrap SE), as the submission form (ens_p5) against the report (n523snap)."""

import json
import sys
from pathlib import Path


def merge(paths):
    """Return (rows, lists by name) over all the files; a molecule in two files is refused."""
    rows, out = [], {"ens_p5": {}, "ens": {}, "report": {}, "base": {}}
    for p in paths:
        d = json.loads(Path(p).read_text())
        for r in d["hold"]:
            rows.append(tuple(r))
        for name in out:
            for k, v in d[name].items():
                s, m = k.split("|", 1)
                if (s, m) in out[name]:
                    raise SystemExit(f"{p}: {k} twice")
                out[name][(s, m)] = v
    return rows, out


def main():
    """Write the pooled numbers."""
    sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04"]
    import fuse2 as F2  # noqa: PLC0415  (DL-BoxII only)
    import varfuse as VF  # noqa: PLC0415

    out_path, paths = Path(sys.argv[1]), sys.argv[2:]
    saved, L = merge(paths)
    rows, _ = VF.load(["n523snap"])  # the rows as the CV builds them (not their JSON copies)
    rows = [r for r in rows if (r[0], r[1]) in L["ens_p5"]]
    if len(rows) != len(saved) or len(rows) != len(L["ens_p5"]):
        raise SystemExit(f"rows {len(rows)}, saved {len(saved)}, lists {len(L['ens_p5'])}: not the same molecules")
    res = dict(files=paths, rows=len(rows),
               p5_vs_report=F2.compare(L["ens_p5"], L["report"], rows),
               ens_vs_base=F2.compare(L["ens"], L["base"], rows),
               first_moves=VF.first_moves(L["ens_p5"], L["report"], rows))
    out_path.write_text(json.dumps(res, indent=1))
    c = res["p5_vs_report"]
    print("pooled LOSO, submission form vs report: %+.4f ± %.4f" % (c["diff"], c["se"]), "first moves", res["first_moves"],
          {s: "%+.4f(%+.1f)" % (v["diff"], v["diff"] / max(v["se"], 1e-9)) for s, v in c["sets"].items()})


if __name__ == "__main__":
    main()
