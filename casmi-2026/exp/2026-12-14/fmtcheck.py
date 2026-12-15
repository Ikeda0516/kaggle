"""12-13 Task 4: the form of a submission.csv (rows, columns, 25 per list, empties, unreadable SMILES, repeats by SMILES and by the metric's key).

  tools/dock.sh run python exp/2026-12-14/fmtcheck.py fetch OUT_DIR owner/slug[@VERSION] ...     downloads submission.csv only
  tools/dock.sh run python exp/2026-12-14/fmtcheck.py check SAMPLE.csv SUB.csv ...               one JSON line a file"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def check(sub, sample, key):
    raw = pd.read_csv(sub, dtype=str, keep_default_na=False)
    want = pd.read_csv(sample, dtype=str, keep_default_na=False)
    out = dict(rows=len(raw), want_rows=len(want), columns=list(raw.columns), columns_ok=list(raw.columns) == list(want.columns),
               ids_ok=set(raw.iloc[:, 0]) == set(want.iloc[:, 0]), ids_unique=bool(raw.iloc[:, 0].is_unique), empty_rows=0, nan_text=0, over25=0,
               under25=0, empty_items=0, unreadable=0, repeat_smiles=0, repeat_key=0, min_len=99)
    for s in raw.iloc[:, 1]:
        if not s.strip():
            out["empty_rows"] += 1
            continue
        items = s.split(";")
        out["nan_text"] += any(x.strip().lower() in ("nan", "none", "null") for x in items)
        out["over25"] += len(items) > 25
        out["under25"] += len(items) < 25
        out["min_len"] = min(out["min_len"], len(items))
        out["empty_items"] += sum(not x.strip() for x in items)
        out["repeat_smiles"] += len(set(items)) < len(items)
        ks = [key(x) for x in items]
        out["unreadable"] += sum(not k for k in ks)
        good = [k for k in ks if k]
        out["repeat_key"] += len(set(good)) < len(good)
    out["pass"] = bool(out["rows"] == out["want_rows"] and out["columns_ok"] and out["ids_ok"] and out["ids_unique"]
                       and not (out["empty_rows"] or out["nan_text"] or out["over25"] or out["empty_items"] or out["unreadable"] or out["repeat_key"]))
    return out


def fetch(out, refs):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    a = KaggleApi()
    a.authenticate()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ref in refs:
        name, _, ver = ref.partition("@")
        with a.build_kaggle_client() as k:
            r = ApiDownloadKernelOutputRequest()
            r.owner_slug, r.kernel_slug = name.split("/")
            r.file_path = "submission.csv"
            if ver:
                r.version_number = int(ver)
            resp = k.kernels.kernels_api_client.download_kernel_output(r)
        f = out / f"{name.split('/')[1]}{'_v' + ver if ver else ''}.csv"
        f.write_bytes(resp.content)
        print(f, len(resp.content), "bytes")


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2], sys.argv[3:])
    else:
        from casmi.data.keys import metric_key
        for f in sys.argv[3:]:
            print(Path(f).name, json.dumps(check(f, sys.argv[2], metric_key)))
