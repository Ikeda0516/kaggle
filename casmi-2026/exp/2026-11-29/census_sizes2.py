"""Sizes of the needed datasets by owner (few calls, slow on purpose)."""

import json
import sys
import time
from pathlib import Path

import pandas as pd


def main():
    """Write {ref: bytes} (-1 = not found)."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    d = Path(sys.argv[1])
    refs = set()
    for f in ("reps_nonbase", "reps_base_new", "reps_base_fam"):
        for s in pd.read_parquet(d / f"{f}.parquet").data:
            refs |= {x for x in s.split(";") if x}
    out = dict.fromkeys(sorted(refs), -1)
    for o in sorted({x.split("/")[0] for x in refs}):
        for page in range(1, 6):
            for k in range(5):
                try:
                    got = api.dataset_list(user=o, page=page)
                    break
                except Exception as e:  # noqa: BLE001
                    print(o, page, repr(e)[:80], flush=True)
                    got = []
                    time.sleep(60 * (k + 1))
            for x in got or []:
                if x.ref in out:
                    out[x.ref] = int(getattr(x, "total_bytes", 0) or 0)
            want = [x for x in refs if x.startswith(o + "/")]
            if len(got or []) < 20 or all(out[x] >= 0 for x in want):
                break
            time.sleep(3)
        time.sleep(3)
        (d / "sizes.json").write_text(json.dumps(out, indent=0))
    for x, v in sorted(out.items(), key=lambda t: -t[1]):
        print(f"{v / 1e6:10.1f} MB {x}", flush=True)


main()
