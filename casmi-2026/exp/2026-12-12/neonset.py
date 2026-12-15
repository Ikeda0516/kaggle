#!/usr/bin/env python3
"""12-12 H-TUNE follow-up (PLAN.md 12-11 22:56 and 12-12): a chain's box lists with neon17 at another point, replayed from
the run's dump (exp/2026-12-11/neondump.py), so the point-cloud and netprop cells can be measured again on them.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH as exp/2026-12-11/neontune.py):
    python exp/2026-12-12/neonset.py SRC_TAG NEW_TAG ALPHA_JN W_LOG RRF_ALPHA [SETS=np2b2f,np3,nk2f,nkf,ev250] [OWN=dir]
For every set: OWN/SRC@s/submission.csv and neon17_dump.json -> OWN/NEW@s/submission.csv (and neonset.json).
A dumped molecule's first entries become neon17's order at the given point (neontune.order); the rest of its list stays;
a molecule without a dump keeps its list. The dump must be taken at the default point, and the default point must give back
SRC's own first entries for every dumped molecule; otherwise nothing is written. NEW must not exist.
Tests: tests/test_neonset.py."""

import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-11"))
import neontune as T  # noqa: E402

OWN = Path("/var/tmp/casmi_base/allnb/own")
SETS = ("np2b2f", "np3", "nk2f", "nkf", "ev250")
SEP = ";"


def rebuild(rows, dump_rows, point, default=T.DEFAULT):
    """rows: [(molecule_id, list text)]; dump_rows: {molecule_id: dump row}. Return (new rows, stats).
    Raise ValueError when the default point does not give back a dumped molecule's first entries."""
    out, changed, dumped, bad = [], 0, 0, []
    for mid, text in rows:
        x = dump_rows.get(mid)
        if x is None:
            out.append((mid, text))
            continue
        dumped += 1
        lst = text.split(SEP)
        top = list(x["top25"])
        k = len(top)
        if [top[i] for i in T.order(x, *default)] != lst[:k]:
            bad.append(mid)
            continue
        new = [top[i] for i in T.order(x, *point)] + lst[k:]
        changed += new != lst
        out.append((mid, SEP.join(new)))
    if bad:
        raise ValueError(f"the default point does not reproduce {len(bad)} lists, first {bad[:5]}")
    return out, dict(molecules=len(rows), dumped=dumped, changed=changed)


def read_csv(path):
    with open(path, newline="") as fh:
        r = list(csv.reader(fh))
    return r[0], [(row[0], row[1]) for row in r[1:]]


def csv_text(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def main(argv):
    src, new = argv[1], argv[2]
    point = (float(argv[3]), float(argv[4]), float(argv[5]))
    opt = dict(x.split("=", 1) for x in argv[6:])
    sets = tuple(opt.get("SETS", ",".join(SETS)).split(","))
    own = Path(opt.get("OWN", str(OWN)))
    for s in sets:
        if (own / f"{new}@{s}").exists():
            sys.exit(f"{new}@{s} exists")
        for f in ("submission.csv", "neon17_dump.json"):
            if not (own / f"{src}@{s}" / f).is_file():
                sys.exit(f"missing {src}@{s}/{f}")
    built = {}
    for s in sets:  # everything in memory first: nothing is written unless every set reproduces
        header, rows = read_csv(own / f"{src}@{s}" / "submission.csv")
        d = json.loads((own / f"{src}@{s}" / "neon17_dump.json").read_text())
        if (d["alpha_jn"], d["w_log"], d["rrf_alpha"]) != T.DEFAULT:
            sys.exit(f"{src}@{s}: the dump was not taken at the default point")
        try:
            out, st = rebuild(rows, {str(x["mid"]): x for x in d["rows"]}, point)
        except ValueError as e:
            sys.exit(f"{src}@{s}: {e}")
        built[s] = (header, out, st)
    for s, (header, out, st) in built.items():
        dst = own / f"{new}@{s}"
        dst.mkdir(parents=True)
        (dst / "submission.csv").write_text(csv_text(header, out))
        (dst / "neonset.json").write_text(json.dumps(dict(src=src, point=list(point), **st)))
        print(s, st, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
