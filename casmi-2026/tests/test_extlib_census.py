"""12-08 H-EXTLIB: exp/2026-12-08/extlib_census.py counts what a library adds beyond the searched ones."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-08"))

import extlib_census as C  # noqa: E402


def test_positive_reads_modes_and_adducts():
    assert C.positive("positive") and C.positive("Positive") and C.positive("[M+H]+")
    assert not C.positive("negative") and not C.positive("[M-H]-") and not C.positive(None)


def test_census_counts_new_structures_and_their_kinds(tmp_path):
    f = tmp_path / "lib.parquet"
    pd.DataFrame({"k": ["A", "A", "B", "C", "", None], "m": ["positive", "negative", "positive", "positive", "x", "y"],
                  "i": ["timsTOF", "qtof", "qtof", "orbitrap", "q", "q"]}).to_parquet(f)
    c, new = C.census(f, "k", "m", "i", searched={"A"}, nps={"B"}, pubchem={"B", "C"})
    assert new == {"B", "C"}
    assert (c["spectra"], c["structures"], c["new_structures"], c["new_spectra"]) == (4, 3, 2, 2)
    assert (c["new_np"], c["new_pubchem"], c["new_np_or_pubchem"], c["new_np_spectra"]) == (1, 2, 2, 1)
    assert c["new_positive_share"] == 1.0
    assert c["new_instruments"] == {"qtof": 1, "orbitrap": 1}
