"""12-08 H-PUBEX: tools/pubex.py moves the published examples' structures to the end of each list."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import pubex  # noqa: E402

KEY = {"A": "KA", "B": "KB", "C": "KC", "D": "KD"}.get


def test_demote_keeps_order_and_moves_bad_to_the_end():
    g = [("A", "KA"), ("B", "KB"), ("C", "KC")]
    assert pubex.demote(g, {"KA"}) == [("B", "KB"), ("C", "KC"), ("A", "KA")]
    assert pubex.demote(g, set()) == g
    assert pubex.demote(g, {"KA", "KC"}) == [("B", "KB"), ("A", "KA"), ("C", "KC")]


def test_demote_never_moves_a_good_guess_down():
    g = [(f"S{i}", f"K{i}") for i in range(30)]
    bad = {"K0", "K3", "K7"}
    new = pubex.demote(g, bad)
    pos_old = {k: i for i, (_, k) in enumerate(g)}
    for i, (_, k) in enumerate(new):
        if k not in bad:
            assert i <= pos_old[k]
    assert len(new) == 25


def test_apply_counts_changed_lists_and_keeps_rows():
    sub = pd.DataFrame({"molecule_id": ["m1", "m2", "m3"], "smiles": ["A;B", "B;C", ""]})
    out, changed = pubex.apply(sub, {"KA"}, KEY)
    assert list(out.molecule_id) == ["m1", "m2", "m3"]
    assert list(out.smiles) == ["B;A", "B;C", ""]
    assert changed == 1
    assert list(sub.smiles) == ["A;B", "B;C", ""]  # the input is not changed


def test_apply_ignores_unreadable_keys():
    sub = pd.DataFrame({"molecule_id": ["m1"], "smiles": ["X;A;B"]})
    out, changed = pubex.apply(sub, {"KA"}, lambda s: None if s == "X" else KEY(s))
    assert list(out.smiles) == ["X;B;A"] and changed == 1
