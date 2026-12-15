"""12-09 H-BOTTLENECK part 2: exp/2026-12-09/mrrtype.py types each molecule's mistake."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09")]

import mrrtype as T  # noqa: E402


def test_mol_type_order_of_the_checks():
    lib = {"L"}
    assert T.mol_type("A", "C6H6", "A", "C6H6", lib) == "hit"
    assert T.mol_type("A", "C6H6", "A", "C6H6", {"A"}) == "hit"  # the answer itself in the library is a hit
    assert T.mol_type("L", "C6H6", "A", "C6H6", lib) == "lib"  # a library isomer counts as lib
    assert T.mol_type("B", "C6H6", "A", "C6H6", lib) == "iso"
    assert T.mol_type("B", "C7H8", "A", "C6H6", lib) == "formula"
    assert T.mol_type(None, None, "A", "C6H6", lib) == "formula"
    assert T.mol_type("B", None, "A", "C6H6", lib) == "formula"  # an unreadable first is not an isomer


def test_summarise_splits_the_loss_and_uses_weights():
    rows = [dict(type="hit", rr=1.0, in_list=True), dict(type="iso", rr=0.5, in_list=True),
            dict(type="lib", rr=0.0, in_list=False), dict(type="formula", rr=0.25, in_list=True)]
    s = T.summarise(rows)
    assert s["n"] == 4 and s["mrr"] == pytest.approx(1.75 / 4) and s["loss"] == pytest.approx(2.25 / 4)
    assert s["iso_in"]["loss"] == pytest.approx(0.5 / 4) and s["lib_out"]["n"] == 1 and s["lib_in"]["n"] == 0
    parts = sum(v["loss"] for k, v in s.items() if isinstance(v, dict))
    assert parts == pytest.approx(s["loss"])
    w = T.summarise(rows, [0.7, 0.1, 0.1, 0.1])
    assert w["mrr"] == pytest.approx(0.7 + 0.05 + 0.025) and w["hit_in"]["share_of_molecules"] == pytest.approx(0.7)
    assert T.summarise([]) == {}
