#!/usr/bin/env python3
"""Write my submissions of the competition to a CSV, for MLflow (12-04).

usage: python3 tools/fetch_subs.py [OUT]   (default: K/work/kaggle_subs.csv)

Read-only use of the Kaggle API (the same call as tools/autosub.py). The
file is written whole or not at all; casmi.track_import reads it.
Tests: tests/test_track_more.py.
"""

import csv
import os
import sys
from pathlib import Path

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
OUT = Path("/home/yuma/kg/casmi/work/kaggle_subs.csv")
FIELDS = ("ref", "date", "description", "status", "publicScore",
          "privateScore", "fileName")
ATTRS = ("ref", "date", "description", "status", "public_score",
         "private_score", "file_name")


def text(s, name):
    """Return an attribute of a submission as text ("" when missing)."""
    v = getattr(s, name, None)
    return "" if v is None else str(v)


def write(subs, path):
    """Write the submissions to path through a temporary file."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    with open(part, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for s in subs:
            w.writerow([text(s, a) for a in ATTRS])
    os.replace(part, path)


def main(argv):
    """Fetch and write."""
    out = Path(argv[0]) if argv else OUT
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    write(api.competition_submissions(COMP, page_size=200), out)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
