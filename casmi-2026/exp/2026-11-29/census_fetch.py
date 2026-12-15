"""Download the data sets of the screening (zip files, never opened here).

usage: python exp/2026-11-29/census_fetch.py SCANDIR OUT HAVE.txt MAX_MB
"""

import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    """Fetch the missing ones, the smallest first."""
    scan, out, have = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    top = float(sys.argv[4]) * 1e6
    sizes = json.loads((scan / "sizes.json").read_text())
    got = set(Path(have).read_text().split())
    for ref, n in sorted(sizes.items(), key=lambda t: t[1]):
        name = ref.replace("/", "__")
        d = out / name
        if name in got or n > top or (d / "OK").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for k in range(5):
            r = subprocess.run(
                ["kaggle", "datasets", "download", "-q", "-d", ref, "-p", d],
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if r.returncode == 0 and list(d.glob("*.zip")):
                (d / "OK").touch()
                break
            print(ref, (r.stderr + r.stdout)[-160:], flush=True)
            time.sleep(45 * (k + 1))
        print(time.strftime("%H:%M"), ref, n, flush=True)
        time.sleep(4)
    print("end", flush=True)


main()
