"""Delete local files whose same copy exists elsewhere.

PLAN.md 11-29, user: 「仮想ディスクの中についても、mdxに転送する
などして、可能な限り空きを作ってください。」
The other side's list comes from `sha256sum -b` there. Right before a
file is deleted it is hashed again here: a changed, hard-linked or
linked file stays.

usage: vdfree.py ROOT LOCAL.sha REMOTE.sha LOG WHERE [--dry]
       [--protect PREFIX ...]
Tests: tests/test_vdfree.py.
"""

import argparse
import hashlib
import os
import re
import stat
from pathlib import Path

LINE = re.compile(r"^([0-9a-f]{64}) \*(.+)$")


def sha(path):
    """Return the sha256 of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse(text):
    """Return {path: sha256}; any odd line stops everything."""
    out = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            raise ValueError(f"not a sha256sum -b line: {line[:80]!r}")
        digest, path = m.groups()
        if path.startswith("/") or ".." in path.split("/") or path in out:
            raise ValueError(f"odd or repeated path: {path[:80]!r}")
        out[path] = digest
    return out


def match(here, there):
    """Return the sorted paths with the same hash on both sides."""
    return sorted(p for p, h in here.items() if there.get(p) == h)


def plain(root, rel):
    """Tell whether rel is a single-link file reached without links."""
    p = Path(root)
    for part in Path(rel).parts:
        p = p / part
        if p.is_symlink():
            return False
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_nlink == 1


def drop(root, here, there, log, where, dry=False, protect=()):
    """Delete the matching files; return (count, bytes)."""
    root, n, size = Path(root), 0, 0
    for rel in match(here, there):
        if rel.startswith(tuple(protect)) or not plain(root, rel):
            continue
        p = root / rel
        if not dry:
            if sha(p) != here[rel]:
                continue
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"{here[rel]} *{rel}\tsame at {where}\n")
        n, size = n + 1, size + p.stat().st_size
        if not dry:
            p.unlink()
    return n, size


def main():
    """Run the command line."""
    ap = argparse.ArgumentParser()
    for name in ("root", "local", "remote", "log", "where"):
        ap.add_argument(name)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--protect", nargs="*", default=[])
    a = ap.parse_args()
    here = parse(Path(a.local).read_text())
    there = parse(Path(a.remote).read_text())
    n, size = drop(
        a.root, here, there, a.log, a.where, a.dry, tuple(a.protect)
    )
    word = "would delete" if a.dry else "deleted"
    print(f"{word} {n} of {len(here)} files, {size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
