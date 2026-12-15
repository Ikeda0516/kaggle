#!/usr/bin/env python3
"""11-24 H-SW505 (PLAN.md): a copy of a public notebook with some configuration lines replaced, for switch sweeps on Trust CV.
Each edit 'OLD=>NEW' replaces one whole code line equal to OLD (ignoring the trailing newline) that occurs exactly once in the code cells.
Variants file (TSV): name <TAB> edit [<TAB> edit ...]; '#' comments; a name with no edit = the unchanged control.
  nbvar.py NB_IN NB_OUT --variant NAME --file VARIANTS.tsv
Tests: tests/test_nbvar.py."""

import argparse, json, os, re, sys


def variants(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        l = l.rstrip("\n")
        if not l.strip() or l.startswith("#"):
            continue
        p = l.split("\t")
        name = p[0].strip()
        if not re.fullmatch(r"[A-Za-z0-9_]{1,40}", name) or name in out:
            raise ValueError(f"bad or repeated variant name {name!r}")
        out[name] = [e for e in p[1:] if e.strip()]
    return out


def apply(nb_in, nb_out, edits):
    nb = json.load(open(nb_in, encoding="utf-8"))
    pairs = []
    for e in edits:
        if "=>" not in e:
            raise ValueError(f"edit without '=>': {e!r}")
        a, b = e.split("=>", 1)
        pairs.append((a.rstrip(), b.rstrip()))
    for a, b in pairs:
        hits = [
            (ci, li)
            for ci, c in enumerate(nb["cells"])
            if c.get("cell_type") == "code"
            for li, l in enumerate(
                c["source"]
                if isinstance(c["source"], list)
                else c["source"].splitlines(True)
            )
            if l.rstrip("\n").rstrip() == a
        ]
        if len(hits) != 1:
            raise ValueError(
                f"{a!r}: {len(hits)} whole-line matches in code cells (need exactly 1)"
            )
        ci, li = hits[0]
        c = nb["cells"][ci]
        src = (
            c["source"]
            if isinstance(c["source"], list)
            else c["source"].splitlines(True)
        )
        src[li] = b + ("\n" if src[li].endswith("\n") else "")
        c["source"] = src
    tmp = str(nb_out) + ".tmp"
    json.dump(
        nb, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1
    )
    os.replace(tmp, nb_out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("nb_in")
    ap.add_argument("nb_out")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--file", required=True)
    a = ap.parse_args(argv)
    v = variants(a.file)
    if a.variant not in v:
        sys.exit(f"no variant {a.variant} in {a.file}")
    apply(a.nb_in, a.nb_out, v[a.variant])
    print(a.variant, len(v[a.variant]), "edits")


if __name__ == "__main__":
    main()
