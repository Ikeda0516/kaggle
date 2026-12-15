#!/usr/bin/env python3
"""12-11 H-NEONA (PLAN.md): put ONE cell of a public notebook into our notebook, right after the cell that precedes it in the public
notebook (matched by its exact text, which must occur exactly once in ours), and merge the public notebook's inputs into our metadata.

usage: python3 exp/2026-12-11/neona.py OURS_DIR PUBLIC_DIR PUB_INDEX SLUG OUT_DIR [--user ikeda0516] [--append]
  --append: put the cell after our last cell instead (for a notebook that lacks the public notebook's preceding cell).
  OURS_DIR / PUBLIC_DIR hold one .ipynb and kernel-metadata.json each; PUB_INDEX is the index (all cells) of the cell to copy.
  The public notebook is data: its cell is copied as text, nothing of it is run here. OUT_DIR must not exist.
Tests: tests/test_neona.py."""

import argparse
import copy
import json
import sys
from pathlib import Path


def text(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def insert(ours, pub, pub_index, append=False):
    """Return a copy of ours with pub's cell pub_index placed after the one cell of ours whose text equals pub's cell pub_index - 1
    (append=True: after our last cell)."""
    if pub_index < 1 or pub_index >= len(pub["cells"]):
        raise ValueError(f"pub_index {pub_index} out of range")
    new = copy.deepcopy(pub["cells"][pub_index])
    anchor = text(pub["cells"][pub_index - 1])
    texts = [text(c) for c in ours["cells"]]
    if text(new) in texts:
        raise ValueError("the cell is already in our notebook")
    hits = [len(texts) - 1] if append else [i for i, t in enumerate(texts) if t == anchor]
    if len(hits) != 1:
        raise ValueError(f"anchor cell found {len(hits)} times in our notebook (need exactly 1)")
    if new.get("cell_type") == "code":
        new["outputs"], new["execution_count"] = [], None
    out = copy.deepcopy(ours)
    out["cells"].insert(hits[0] + 1, new)
    return out


def merged(a, b):
    return list(a) + [x for x in b if x not in a]


def metadata(ours, pub, user, slug):
    out = copy.deepcopy(ours)
    out.update(id=f"{user}/{slug}", title=slug, code_file=f"{slug}.ipynb")
    for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"):
        if k in ours or k in pub:
            out[k] = merged(ours.get(k, []), pub.get(k, []))
    return out


def one(d, pattern):
    hits = sorted(Path(d).glob(pattern))
    if len(hits) != 1:
        sys.exit(f"{d}: expected one {pattern}, found {len(hits)}")
    return hits[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("public")
    ap.add_argument("pub_index", type=int)
    ap.add_argument("slug")
    ap.add_argument("out")
    ap.add_argument("--user", default="ikeda0516")
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists")
    ours = json.loads(one(a.ours, "*.ipynb").read_text())
    pub = json.loads(one(a.public, "*.ipynb").read_text())
    nb = insert(ours, pub, a.pub_index, append=a.append)
    md = metadata(json.loads((Path(a.ours) / "kernel-metadata.json").read_text()),
                  json.loads((Path(a.public) / "kernel-metadata.json").read_text()), a.user, a.slug)
    out.mkdir(parents=True)
    (out / f"{a.slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps(md, ensure_ascii=False, indent=1))
    print(f"wrote {out}: {len(nb['cells'])} cells (was {len(ours['cells'])}), {len(md.get('dataset_sources', []))} datasets")


if __name__ == "__main__":
    main()
