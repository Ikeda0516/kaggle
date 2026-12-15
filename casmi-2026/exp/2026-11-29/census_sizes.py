"""Total size of every dataset the representatives need (listing only)."""

import json
import sys
import time
from pathlib import Path

import pandas as pd


def main():
    """Write {ref: bytes} (-1 = not readable)."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    d = Path(sys.argv[1])
    refs = set()
    for f in ("reps_nonbase", "reps_base_new", "reps_base_fam"):
        for s in pd.read_parquet(d / f"{f}.parquet").data:
            refs |= {x for x in s.split(";") if x}
    out = {}
    for x in sorted(refs):
        n, tok, files = 0, None, 0
        try:
            for _ in range(60):
                r = api.dataset_list_files(x, page_token=tok, page_size=200)
                for f in r.files:
                    n += int(getattr(f, "total_bytes", 0) or 0)
                    files += 1
                tok = getattr(r, "next_page_token", None)
                if not tok:
                    break
                time.sleep(0.3)
            out[x] = [n, files]
        except Exception as e:  # noqa: BLE001
            out[x] = [-1, repr(e)[:80]]
        time.sleep(0.4)
    (d / "sizes.json").write_text(json.dumps(out, indent=0))
    big = sorted(out.items(), key=lambda t: -t[1][0])
    print(len(out), "datasets", sum(max(0, v[0]) for v in out.values()) / 1e9, "GB")
    for x, v in big:
        print(f"{v[0] / 1e6:10.1f} MB {v[1]} {x}")


main()
