"""tools/vdfree.py: delete local files that exist elsewhere."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vdfree  # noqa: E402  (the repository is not a package)

A, B = "a" * 64, "b" * 64


def test_only_equal_path_and_hash_match():
    here = vdfree.parse(f"{A} *d/x\n{B} *d/y\n{A} *d/only\n")
    there = vdfree.parse(f"{A} *d/x\n{A} *d/y\n{B} *else\n")
    assert vdfree.match(here, there) == ["d/x"]


@pytest.mark.parametrize(
    "text",
    [
        f"{A} *../x\n",
        f"{A} */abs\n",
        f"\\{A} *d\\nx\n",
        "short *d/x\n",
        f"{A} *d/x\n{B} *d/x\n",
    ],
)
def test_odd_lines_stop_everything(text):
    with pytest.raises(ValueError):
        vdfree.parse(text)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "root"
    (root / "d").mkdir(parents=True)
    for n in ("x", "y", "keep"):
        (root / "d" / n).write_text(n)
    here = {p: vdfree.sha(root / p) for p in ("d/x", "d/y", "d/keep")}
    return root, here, tmp_path / "log.txt"


def test_drop_removes_the_matches_and_logs_them(tree):
    root, here, log = tree
    there = {k: here[k] for k in ("d/x", "d/y")}
    n, size = vdfree.drop(root, here, there, log, "dlbox:/there")
    assert (n, size) == (2, 2)
    assert [p.name for p in (root / "d").iterdir()] == ["keep"]
    text = log.read_text()
    assert "d/x" in text and "dlbox:/there" in text and "keep" not in text


def test_dry_run_deletes_nothing(tree):
    root, here, log = tree
    assert vdfree.drop(root, here, here, log, "t", dry=True)[0] == 3
    assert len(list((root / "d").iterdir())) == 3 and not log.exists()


def test_changed_linked_or_open_files_stay(tree):
    root, here, log = tree
    (root / "d/x").write_text("changed")
    os.link(root / "d/y", root / "d/second")
    (root / "d/keep").unlink()
    (root / "d/keep").symlink_to(root / "d/x")
    assert vdfree.drop(root, here, here, log, "t")[0] == 0
    assert (root / "d/x").exists() and (root / "d/y").exists()


def test_a_link_in_the_path_is_not_followed(tree, tmp_path):
    root, here, log = tree
    (root / "d").rename(tmp_path / "moved")
    (root / "d").symlink_to(tmp_path / "moved")
    assert vdfree.drop(root, here, here, log, "t")[0] == 0
    assert (tmp_path / "moved/x").exists()


def test_protected_paths_stay(tree):
    root, here, log = tree
    n, _ = vdfree.drop(root, here, here, log, "t", protect=("d/k",))
    assert n == 2 and (root / "d/keep").exists()
