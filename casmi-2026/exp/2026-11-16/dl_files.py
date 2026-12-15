"""11-16: a Kaggle dataset file by file (the bundle download of dmitriigluzdov/casmi26-fold-safe-fpnet answers 404). Files are saved as they
come (never unpacked here). Run: tools/dock.sh run python exp/2026-11-16/dl_files.py OWNER/SLUG -> ext/kaggle/zip/OWNER__SLUG/files/"""

import os, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi

d = sys.argv[1]
out = f"/home/yuma/kg/casmi/ext/kaggle/zip/{d.replace('/', '__')}/files"
os.makedirs(out, exist_ok=True)
api = KaggleApi()
api.authenticate()
names = []
tok = None
while True:
    r = api.dataset_list_files(d, page_token=tok, page_size=200)
    fs = r.files or []
    names += [(f.name, getattr(f, "total_bytes", 0) or 0) for f in fs]
    tok = getattr(r, "next_page_token", None)
    if not tok or not fs:
        break
print(len(names), "files", sum(b for _, b in names) / 1e9, "GB", flush=True)
bad = 0
for n, b in names:
    sub = os.path.join(out, os.path.dirname(n))
    os.makedirs(sub, exist_ok=True)
    if any(
        os.path.exists(os.path.join(sub, os.path.basename(n) + e))
        for e in ("", ".zip")
    ):
        continue
    try:
        api.dataset_download_file(d, n, path=sub, quiet=True)
    except Exception as e:
        bad += 1
        print("FAILED", n, type(e).__name__, str(e)[:150], flush=True)
    time.sleep(0.3)
got = sum(len(f) for _, _, f in os.walk(out))
print("done:", got, "files on disk, failed", bad)
if not bad:
    open(os.path.join(os.path.dirname(out), ".done"), "w").close()
