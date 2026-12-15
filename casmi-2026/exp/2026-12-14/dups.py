"""12-13 Task 2: candidates of one list with the same METRIC key (a later copy can never score and pushes the rest down one rank).
  $PY exp/2026-12-14/dups.py TAG ...     (DL-BoxII) report: lists with copies, the ranks, what dropping the later copies does to the MRR"""
import csv
import sys
from pathlib import Path

sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09", "exp/2026-12-11", "exp/2026-12-12"]
import metric  # noqa: E402

csv.field_size_limit(1 << 24)
OWN = Path("/var/tmp/casmi_base/allnb/own")


def main():
    import netlib as N  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from neglib import rr_of  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    rows = N.box_rows()
    ans = {(r[0], r[1]): r[3] for r in rows}
    ans |= {("ev250", m): k for m, k in answers_of("ev250").items()}
    for tag in sys.argv[1:]:
        for s in (*N.BOX, "ev250"):
            f = OWN / f"{tag}@{s}" / "submission.csv"
            if not f.is_file():
                continue
            mols = [m for (a, m) in ans if a == s]
            K = E.key_lists(f, mols)
            raw = {r["molecule_id"]: [x.strip() for x in r["smiles"].split(";")] for r in csv.DictReader(open(f, newline=""))}
            n = none = better = 0
            gain, ex = 0.0, []
            for m in mols:
                k = K.get(m, [])
                none += any(x is None for x in k)
                seen, ded, at = set(), [], []
                for i, x in enumerate(k):
                    if x is None or x not in seen:
                        ded.append(x)
                        seen.add(x)
                    else:
                        at.append(i + 1)
                if at:
                    n += 1
                    d = rr_of(ded, ans[(s, m)]) - rr_of(k, ans[(s, m)])
                    gain += d
                    better += d > 0
                    if len(ex) < 3:
                        j = at[0] - 1
                        ex.append((m, at[:4], raw[m][k.index(k[j])][:90], raw[m][j][:90]))
            print(tag, s, "n", len(mols), "lists with copies", n, "with an unparsable guess", none, "answers that move up", better, "sum of RR gain", round(gain, 4), flush=True)
            for e in ex:
                print("   ", e)
    assert metric.ik14("C")


if __name__ == "__main__":
    main()
