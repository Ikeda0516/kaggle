"""Check that a formatter changed only the layout, then install files.

H-TOOLING (PLAN.md 11-29). A file is replaced only when its syntax tree
is the same before and after (docstrings may move their indentation),
by writing a new file beside it and renaming it, so that a running tool
never reads a half-written file. One refused file stops everything.

usage: format_check.py NEW_ROOT LIVE_ROOT LISTFILE [--install]
Tests: tests/test_tooling_phase1.py.
"""

import argparse
import ast
import inspect
import os
import sys
from pathlib import Path

SCOPES = (
    ast.Module,
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


def tree(source):
    """Return the syntax tree as text, docstrings cleaned."""
    root = ast.parse(source)
    for node in ast.walk(root):
        if not isinstance(node, SCOPES) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            text = inspect.cleandoc(first.value.value)
            lines = [x.rstrip() for x in text.splitlines()]
            first.value.value = "\n".join(lines).strip()
    return ast.dump(root)


def same(old, new):
    """Tell whether two sources are the same program."""
    return tree(old) == tree(new)


def install(new_root, live_root, names, write=True):
    """Install the files; return the refused names (then none moved)."""
    new_root, live_root = Path(new_root), Path(live_root)
    changed, bad = [], []
    for name in names:
        old = (live_root / name).read_text(encoding="utf-8")
        new = (new_root / name).read_text(encoding="utf-8")
        if old == new:
            continue
        (changed if same(old, new) else bad).append(name)
    if bad or not write:
        return bad
    for name in changed:
        live = live_root / name
        part = live.with_name(live.name + ".fmt_part")
        part.write_text(
            (new_root / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
        os.chmod(part, live.stat().st_mode & 0o777)
        os.replace(part, live)
    return []


def main():
    """Run the command line."""
    ap = argparse.ArgumentParser()
    for name in ("new_root", "live_root", "list"):
        ap.add_argument(name)
    ap.add_argument("--install", action="store_true")
    a = ap.parse_args()
    names = Path(a.list).read_text().split("\n")
    names = [n for n in names if n]
    bad = install(a.new_root, a.live_root, names, a.install)
    for name in bad:
        print("DIFFERENT PROGRAM:", name)
    print(f"{len(names)} files checked, {len(bad)} refused")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
