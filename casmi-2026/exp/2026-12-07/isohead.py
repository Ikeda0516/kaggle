"""12-07 (R-065): headroom of the forward-model isomer step in n523.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools):
    python exp/2026-12-07/isohead.py OUT.json [TAG]      (TAG default n523snap)

n523's code cell 36 re-orders candidates of the same formula with
ICEBERG/GLACIER spectra. For the snapshots around it (c35 = before,
c36 = after, final) and each v4 set: MRR, and the "oracle isomer" MRR
where the answer moves above every same-formula candidate ahead of it
(the best any forward model can do inside the list). Also how many
molecules have a same-formula decoy above the answer. Untrusted lists
are parsed in a child with limits (--child). Reading only, no choice.
"""

import csv
import json
import resource
import subprocess
import sys
import uuid
from pathlib import Path

sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-05"]
TOP = 25


def child(path, want, dest):
    """Write {molecule: [formula, ...]} of an untrusted list (same entries as casmi.allnb.keys_job)."""
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (1800, 1810))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    ids = set(json.loads(Path(want).read_text()))
    csv.field_size_limit(1 << 20)
    memo, out = {}, {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = csv.reader(f)
        head = next(rows, [])
        if len(head) > 20 or not {"molecule_id", "smiles"} <= set(head):
            raise SystemExit(2)
        m_at, s_at = head.index("molecule_id"), head.index("smiles")
        for n, row in enumerate(rows):
            if n > 200_000:
                break
            if len(row) <= max(m_at, s_at) or row[m_at] not in ids or row[m_at] in out:
                continue
            g = []
            for x in [x.strip() for x in row[s_at][:200_000].split(";")[:TOP]]:
                if not x:
                    continue
                if x not in memo:
                    mol = Chem.MolFromSmiles(x) if len(x) < 2000 else None
                    memo[x] = CalcMolFormula(mol) if mol else None
                g.append(memo[x])
            out[row[m_at]] = g
    Path(dest).write_text(json.dumps(out))


def lists_of(path, mols):
    """Return {molecule: [[key, formula], ...]}: keys from the cached key child, formulas from this child."""
    import sameenv as E

    keys = E.key_lists(path, mols)
    forms = formulas_of(path, mols)
    out = {}
    for m, ks in keys.items():
        fs = forms.get(m, [])
        assert len(fs) == len(ks), (path, m)
        out[m] = [[k, f] for k, f in zip(ks, fs)]
    return out


def formulas_of(path, mols):
    """Run the child on one file."""
    stem = Path("tmp") / f"isohead_{uuid.uuid4().hex}"
    want, dest = Path(f"{stem}.want"), Path(f"{stem}.out")
    want.parent.mkdir(exist_ok=True)
    want.write_text(json.dumps(sorted(mols)))
    try:
        cmd = [sys.executable, __file__, "--child", str(path), str(want), str(dest)]
        subprocess.run(cmd, timeout=1900, check=True)
        return json.loads(dest.read_text())
    finally:
        want.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)


def ranks(g, a):
    """Return (rank or 0, oracle rank or 0, same-formula decoys above)."""
    keys = [k for k, _ in g]
    if a not in keys:
        return 0, 0, 0
    r = keys.index(a)
    fa = g[r][1]
    above = sum(1 for k, f in g[:r] if f is not None and f == fa and k != a)
    return r + 1, r + 1 - above, above


def main():
    """Write the table."""
    import allnb_hold as H
    import numpy as np
    import sameenv as E
    import tailcut as T

    out_path = Path(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else "n523snap"
    res, rows, per = {}, [], {}
    for s in H.SETS:
        ans, grp = H.answers(s), H.pack_lists(s)[2]
        mols = sorted(m for m in ans if grp.get(m) in H.SHARE)
        rows += [(s, m, grp[m], ans[m]) for m in mols]
        d = E.OWN / f"{tag}@{s}"
        snaps = T.snapshots(d)
        files = {"c35": T.at_or_before(snaps, 35), "c36": T.at_or_before(snaps, 36),
                 "final": d / "submission.csv"}
        for name, f in files.items():
            L = lists_of(f, mols)
            rr, orr, dec = [], [], 0
            for m in mols:
                r, o, above = ranks(L.get(m, []), ans[m])
                rr.append(1 / r if r else 0.0)
                orr.append(1 / o if o else 0.0)
                dec += above > 0
            per.setdefault(name, {}).setdefault("rr", []).extend(rr)
            per[name].setdefault("orr", []).extend(orr)
            row = dict(file=f.name, mrr=round(float(np.mean(rr)), 4),
                       oracle_iso=round(float(np.mean(orr)), 4), decoy_above=dec, n=len(mols))
            res.setdefault(s, {})[name] = row
            print(s, name, row, flush=True)
    w, _ = H.weights(rows)
    res["v4"] = {n: dict(mrr=round(float(w @ np.array(v["rr"])), 4),
                         oracle_iso=round(float(w @ np.array(v["orr"])), 4)) for n, v in per.items()}
    print("v4", res["v4"], flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(*sys.argv[2:5])
    else:
        main()
