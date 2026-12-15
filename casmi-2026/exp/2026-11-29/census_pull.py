"""Pull the text of every public notebook in the census (never executed).

usage: python exp/2026-11-29/census_pull.py LIST.json OUTDIR
OUTDIR/<owner>__<slug>/ gets the notebook and kernel-metadata.json.
"""

import json
import sys
import time
from pathlib import Path


def main():
    """Pull what is missing; a failure is written to failed.tsv."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    rows = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    done = bad = streak = 0
    for i, r in enumerate(rows):
        d = out / r["ref"].replace("/", "__")
        if (d / "kernel-metadata.json").exists():
            continue
        for k in range(4):
            try:
                d.mkdir(exist_ok=True)
                api.kernels_pull(r["ref"], path=str(d), metadata=True)
                done, streak = done + 1, 0
                break
            except Exception as e:  # noqa: BLE001
                text = repr(e)[:200]
                if "429" in text or "Too Many" in text:
                    time.sleep(30 * (k + 1))
                    continue
                if k == 1:
                    with open(out / "failed.tsv", "a") as f:
                        f.write(f"{r['ref']}\t{text!r}\n")
                    bad, streak = bad + 1, streak + 1
                    break
                time.sleep(2)
        if streak >= 40:
            print("forty failures in a row: stopping", flush=True)
            break
        if i % 100 == 0:
            print(i, len(rows), "pulled", done, "failed", bad, flush=True)
        time.sleep(0.4)
    print("end", len(rows), "pulled", done, "failed", bad, flush=True)


if __name__ == "__main__":
    main()
