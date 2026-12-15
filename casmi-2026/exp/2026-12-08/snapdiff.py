"""12-08 H-MULTIFAM2 prep: which stage snapshots of another chain's box run are the same lists as n523snap's (the shared cells).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04): python exp/2026-12-08/snapdiff.py TAG [SET]
Prints, per cell of TAG, the share of molecules whose top-25 key list equals n523snap's list at the same cell (same box, separate
runs; untrusted files read through sameenv.key_lists)."""

import sys

sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]


def main():
    import multifam as MF
    import sameenv as E
    import varfuse as VF
    tag = sys.argv[1]
    sets = sys.argv[2:] or ["np3"]
    rows, _ = VF.load(["n523snap"])
    rows = [r for r in rows if r[0] in sets]
    a, ca = MF.snap_lists(E, "n523snap", rows)
    b, cb = MF.snap_lists(E, tag, rows)
    for c in cb:
        la = a.get(f"n523snap_c{c}")
        lb = b[f"{tag}_c{c}"]
        if la is None:
            print(f"c{c}: n523snap has no such cell")
            continue
        same = sum(1 for r in rows if la.get((r[0], r[1]), [])[:25] == lb.get((r[0], r[1]), [])[:25])
        first = sum(1 for r in rows if (la.get((r[0], r[1])) or [None])[0] == (lb.get((r[0], r[1])) or [None])[0])
        print(f"c{c}: same list {same}/{len(rows)}, same first {first}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
