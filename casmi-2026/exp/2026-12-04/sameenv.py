"""H-SAMEENV (PLAN.md 12-04 10:57): the versions in the same box, v4 table.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib):
    python exp/2026-12-04/sameenv.py OUT.json

Every list was made in the same box (allnb.mounts, no keys, no network)
by exp/2026-12-04/box_nb.py (own/<tag>@<set>/) or by the screening's deep
lane (subs/<id>@<set>.csv). Untrusted files are read the screening's way:
casmi.allnb's child process turns them into key lists. All molecules of
each set (both halves), keyed by the metric's key; v4 shares and the
within-part bootstrap of exp/2026-12-03/allnb_hold.py. A version without a
list for a set is "missing" there; the v4 total of a pair uses only the
sets both have. Report only: the choice belongs to the user.
"""

import json
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, "exp/2026-12-03")

import allnb_hold as H  # noqa: E402
from casmi import allnb  # noqa: E402

ROOT = H.ROOT
OWN, SUBS = ROOT / "own", ROOT / "subs"
REF = "n520"
# without the ahmedberatozer family first (b134 / b117 / b118 / b120 read
# its datasets; b134 fell to Public 0.417, EXP-140)
ALLNB4 = ("a076", "a090", "a091", "a096", "a097", "b125", "b128", "b135",
          "b140", "b141", "b117", "b118", "b120", "b134",
          "b144",  # 12-07: gedouluhui/casmi26-p2s-v2-fork-0-481-claim (np3 +0.049 in ALLNB)
          "b156",  # 12-08: zelza0/casmi-481-s1-scorer-ensemble (np3 +0.052 in ALLNB)
          "b157", "a072", "a095")  # 12-08: asanashirov/casmi26-v1200-ultimate-apex


def sources(s):
    """Return {version: file} of a set (only files that exist)."""
    own = OWN / f"p5b134nb@{s}"
    cand = {
        "0.505": [own / "submission_before_post.csv"],
        # 12-06 EXP-153: this list came from casmi-own-p5b134 with its extra
        # datasets mounted, so it is NOT the submitted p5d1 (p5d1mix).
        "p5d1mix": [own / "submission_p5d1.csv", OWN / f"b134part@{s}/p5d1.csv"],
        "p5d1pure": [OWN / f"p5d1snap@{s}/submission.csv"],  # H-PUREFUSE
        "p5b134": [own / "submission.csv", OWN / f"b134part@{s}/fused.csv"],
    }
    for v in ("n520", "n521a", "n521b", "n512", "n522", "n520P5",
              "n521aP5", "n521bP5",
              "n522P5",  # ...P5: exp/2026-12-04/p5off.py (H-ENDGAME E2)
              "n523snap", "n524snap", "n523snapP5",
              "n524snapP5",  # 12-05 H-SAMEENV2
              "e159snap", "rstabsnap", "e159snapP5", "rstabsnapP5",  # 12-07 H-SAMEENV3
              "k527snap", "k527snapP5",  # 12-07 H-SAMEENV4
              "s531snap", "s531snapP5",  # 12-08 H-SAMEENV5
              "s531no7",  # 12-09 H-NO7: s531snap with Stage 7 inert
              "n523no7",  # 12-09 H-NO7C: n523snap with Stage 7 rank-1 promotions as rank-2 inserts
              "n524no7",  # 12-10 H-NO7D: the same one line on n524snap
              "s531no7ns",  # 12-10 H-NO7NS: s531no7 with STRAT off
              "s531neon",  # 12-10 H-NEON17: cosmorin's 0.532 notebook (s531 + neon17 cell 39)
              "s531neonno7",  # 12-11 H-NEONA: s531neon with EXTLIB_TAU 9.0 (+ the neon17 dump)
              "s531neondump",  # 12-11 H-TUNE: s531neon + the neon17 dump (same output)
              "n524neon",  # 12-11 H-NEONC: n524snap + the neon17 cell (own 8 nets only)
              "s531neonpc",  # 12-11 H-PCNET: s531neon + the Kaggle point-cloud cell (exp/2026-12-11/pcnet.py)
              "s531neontune",  # 12-12 H-TUNEPC: s531neondump with neon17 at the H-TUNE point (exp/2026-12-12/neonset.py)
              "s531neontunepc",  # 12-12 H-TUNEPC: s531neontune + the Kaggle point-cloud cell (exp/2026-12-11/pcnet.py)
              "nostratneon", "nostratneonpc",  # 12-13 H-NOSTRATFULL: s531neon(pc) without STRAT and the rank-1 swap (exp/2026-12-14/nostrat_full.py)
              "n524neonpc",  # 12-13 H-N524PC: n524neon + the Kaggle point-cloud cell
              "n523mf",  # 12-08 H-MULTIFAM: the notebook's cell in the box (exp/2026-12-08/box_mf.py)
              "n523mfall"):  # 12-08 H-MFSIZE: the all-data bundle's cell in the box (in-sample on hold: not CV)
        cand[v] = [OWN / f"{v}@{s}/submission.csv", SUBS / f"{v}@{s}.csv"]
    # 12-08 H-NOSTRAT: k527 right after its e160 cell, before STRAT
    cand["nostrat"] = [OWN / f"k527snap@{s}/snap_c36.csv"]
    # 12-06 H-FUSE3: ALLNB notebooks that ran on all four sets (box lists)
    for v in ALLNB4:
        cand[v] = [SUBS / f"{v}@{s}.csv"]
    out = {}
    for v, fs in cand.items():
        for f in fs:
            if f.is_file() and f.stat().st_size > 0:
                out[v] = f
                break
    return out


def key_lists(path, ids):
    """Return {molecule: keys} of a file through the screening's child."""
    stem = ROOT / "tmp" / f"sameenv_{uuid.uuid4().hex}"
    want, dest = Path(f"{stem}.want"), Path(f"{stem}.keys")
    want.write_text(json.dumps(sorted(ids)))
    try:
        cmd = [sys.executable, "-m", "casmi.allnb", "keys", str(path),
               str(want), str(dest), str(ROOT / "keys" / "cache.sqlite")]
        rc = subprocess.run(cmd, timeout=allnb.SCORE_S + 60).returncode
        if rc != 0 or not dest.exists():
            raise RuntimeError(f"{path}: keys rc={rc}")
        return json.loads(dest.read_text())
    finally:
        want.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)


def main():
    """Write the table."""
    out_path = Path(sys.argv[1])
    rows, rr, have = [], {}, {}
    for s in H.SETS:
        ans = H.answers(s)
        groups = H.pack_lists(s)[2]
        mols = sorted(m for m in ans if groups.get(m) in H.SHARE)
        src = sources(s)
        at = len(rows)
        rows += [(s, m, groups[m], ans[m]) for m in mols]
        for v, f in src.items():
            lists = key_lists(f, mols)
            got = {(s, m): g for m, g in lists.items()}
            r = H.rr_of(got, rows[at:])
            rr.setdefault(v, {})[s] = (at, r, len(lists))
            have.setdefault(v, set()).add(s)
        print(s, len(mols), {v: str(f.relative_to(ROOT)) for v, f in src.items()},
              flush=True)
    res = dict(per_set={}, pairs={}, files={})
    for v in rr:
        for s, (at, r, n_list) in rr[v].items():
            idx = [i for i in range(len(rows)) if rows[i][0] == s]
            res["per_set"].setdefault(v, {})[s] = dict(
                mrr=round(float(r.mean()), 4), n=len(idx), listed=n_list)
    for v in rr:
        if v == REF or REF not in rr:
            continue
        sets = sorted(have[v] & have[REF])
        if not sets:
            continue
        idx = [i for i in range(len(rows)) if rows[i][0] in sets]
        sub = [rows[i] for i in idx]
        w, parts = H.weights(sub)
        pos = {i: j for j, i in enumerate(idx)}

        def full(name):
            a = np.zeros(len(idx))
            for s in sets:
                at, r, _ = rr[name][s]
                for k in range(len(r)):
                    a[pos[at + k]] = r[k]
            return a

        a, b = full(v), full(REF)
        d = a - b
        res["pairs"][v] = dict(
            sets=sets, v4=round(float((w * a).sum()), 4),
            ref_v4=round(float((w * b).sum()), 4),
            diff=round(float((w * d).sum()), 4),
            se=round(H.boot_se(d, parts, w), 4),
            better=int((d > 0).sum()), worse=int((d < 0).sum()),
        )
    out_path.write_text(json.dumps(res, indent=1))
    for v, p in res["pairs"].items():
        z = p["diff"] / p["se"] if p["se"] else float("nan")
        read = ("above" if z > 2 else "below" if z < -2 else
                "not distinguishable")
        print(f"{v:7s} - {REF}: {p['diff']:+.4f} SE {p['se']:.4f} "
              f"({read}; sets {','.join(p['sets'])}; v4 {p['v4']} vs "
              f"{p['ref_v4']}; better {p['better']} worse {p['worse']})")
    for v, d in res["per_set"].items():
        print(v, {s: (x["mrr"], x["n"], x["listed"]) for s, x in d.items()})


if __name__ == "__main__":
    main()
