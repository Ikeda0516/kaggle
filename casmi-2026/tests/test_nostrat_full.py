import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-14"))
import nostrat_full as N  # noqa: E402


def nb(*src):
    return {"cells": [{"cell_type": "code", "source": s.splitlines(keepends=True)} for s in src]}


STRAT = "# s\nSTRAT_ON = True\nX = 1\n"
SWAP = "import json as _c2j\n\nC2_ARM = 'a'\n_C2_Z = 2\n"


def test_two_edits_only():
    a = nb("a = 1\n", STRAT, SWAP, "b = a\n")
    b = N.patch(a)
    t = [N.text(c) for c in b["cells"]]
    assert len(t) == 3 and t[0] == "a = 1\n" and t[2] == "b = a\n"
    assert "STRAT_ON = False" in t[1] and "STRAT_ON = True" not in t[1] and t[1].count("\n") == 3
    assert N.text(a["cells"][1]) == STRAT  # the input is not changed


def test_refuses_missing_or_double():
    with pytest.raises(ValueError):
        N.patch(nb("a = 1\n", SWAP))
    with pytest.raises(ValueError):
        N.patch(nb(STRAT))
    with pytest.raises(ValueError):
        N.patch(nb(STRAT, SWAP, SWAP))


def test_refuses_when_a_later_cell_needs_the_swap_cell():
    with pytest.raises(ValueError):
        N.patch(nb(STRAT, SWAP, "print(_C2_Z)\n"))
    with pytest.raises(ValueError):
        N.patch(nb(STRAT, SWAP, "print(globals().get('_C2_Z'))\n"))
    N.patch(nb(STRAT, SWAP, "_C2_Z = 5\nprint(_C2_Z)\n"))
