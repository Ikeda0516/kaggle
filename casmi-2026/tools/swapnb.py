#!/usr/bin/env python3
"""Our submission notebook with another Engine-1 FPNet (11-18, H-SWAP in PLAN.md).

The public 0.492 notebook (rogersjohnson/casmi26-l4-lam035) embeds its pipeline as base64 (FROZEN_B64) and checks it against FROZEN_SHA256.
In the embedded pipeline, Engine 1 takes its fingerprint model from
    _FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)
This tool changes only that line, so that our weights (a private dataset with a directory DIRNAME holding fpnet_full1.pt) come first and the
public weights stay the fallback:
    _FULL = glob.glob('/kaggle/input/**/DIRNAME/**/fpnet_full1.pt', recursive=True) or glob.glob(<the original pattern>, recursive=True)
then re-encodes FROZEN_B64, replaces FROZEN_SHA256 and writes kernel-metadata.json: the base's inputs + our dataset, private, our user, the
base's GPU / internet / image settings. Everything else is byte for byte the public notebook.
  swapnb.py --base competition/code/public/casmi26-l4-lam035 --dataset ikeda0516/casmi26-fpnet-ftnobce --dirname casmi26-fpnet-ftnobce \
            --slug casmi-own-swap-ft0 --out DIR [--user ikeda0516]
Tests: tests/test_swapnb.py."""

import argparse, base64, hashlib, json, re
from pathlib import Path

ORIG = "_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)"


def patch_frozen(frozen_text, dirname):
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]{2,60}", dirname), "bad dirname"
    assert frozen_text.count(ORIG) == 1, (
        f"the Engine-1 FPNet line occurs {frozen_text.count(ORIG)} times (expected 1)"
    )
    new = (
        f"_FULL = glob.glob('/kaggle/input/**/{dirname}/**/fpnet_full1.pt', recursive=True) or "
        f"glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # own weights first (H-SWAP)"
    )
    # the frozen notebook is JSON: the line sits inside a JSON string, where quotes are not escaped (single quotes) -> a plain replace is safe
    return frozen_text.replace(ORIG, new)


def patch_notebook(nb, dirname):
    cells = [
        i
        for i, c in enumerate(nb["cells"])
        if "FROZEN_B64 = '" in "".join(c.get("source", ""))
    ]
    assert len(cells) == 1, f"FROZEN_B64 in {len(cells)} cells"
    i = cells[0]
    src = "".join(nb["cells"][i]["source"])
    m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", src)
    h = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", src)
    assert m and h, "FROZEN_B64 / FROZEN_SHA256 not found"
    raw = base64.b64decode(m.group(1))
    assert hashlib.sha256(raw).hexdigest() == h.group(1), (
        "the base notebook's own pin does not match"
    )
    new = patch_frozen(raw.decode("utf-8"), dirname).encode("utf-8")
    json.loads(new)  # still a valid notebook
    src = src.replace(
        m.group(1), base64.b64encode(new).decode("ascii"), 1
    ).replace(h.group(1), hashlib.sha256(new).hexdigest(), 1)
    nb["cells"][i]["source"] = src
    return nb, hashlib.sha256(new).hexdigest()


def metadata(base_meta, slug, user, dataset, code_file):
    m = dict(base_meta)
    for k in ("id_no",):
        m.pop(k, None)
    m.update(
        id=f"{user}/{slug}", title=slug, code_file=code_file, is_private=True
    )
    m["dataset_sources"] = list(base_meta.get("dataset_sources") or []) + (
        [dataset]
        if dataset not in (base_meta.get("dataset_sources") or [])
        else []
    )
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dirname", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--user", default="ikeda0516")
    a = ap.parse_args(argv)
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]{2,49}", a.slug), "bad slug"
    b = Path(a.base)
    meta = json.loads((b / "kernel-metadata.json").read_text())
    nb = json.loads((b / meta["code_file"]).read_text())
    nb, sha = patch_notebook(nb, a.dirname)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    cf = f"{a.slug}.ipynb"
    (o / cf).write_text(json.dumps(nb, ensure_ascii=False))
    (o / "kernel-metadata.json").write_text(
        json.dumps(metadata(meta, a.slug, a.user, a.dataset, cf), indent=1)
    )
    print(
        f"wrote {o / cf} (pipeline sha {sha[:12]}) and kernel-metadata.json ({a.user}/{a.slug}, private, + {a.dataset})"
    )


if __name__ == "__main__":
    main()
