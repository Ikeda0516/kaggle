"""12-08 H-EXTLIB: exp/2026-12-08/extlib_d.py keeps only the spectra the chain cannot already find."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-08"))

import extlib_d as D  # noqa: E402


def test_mode_of_reads_modes_and_adducts():
    assert D.mode_of("Positive") == "positive" and D.mode_of("POS") == "positive" and D.mode_of("[M+H]+") == "positive"
    assert D.mode_of("negative") == "negative" and D.mode_of("[M-H]-") == "negative"
    assert D.mode_of(None) == "" and D.mode_of("unknown") == ""


def test_clean_peaks_drops_bad_peaks_and_sorts():
    mz, it = D.clean_peaks([300.0, 0.0, 100.0, 200.0, np.nan], [1.0, 5.0, 2.0, 0.0, 1.0])
    assert mz.tolist() == [100.0, 300.0] and it.tolist() == [2.0, 1.0]
    assert mz.dtype == np.float32
    mz, it = D.clean_peaks(None, None)
    assert len(mz) == 0


def test_keep_rows_applies_every_rule():
    df = pd.DataFrame(dict(
        inchikey14=["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE", "FFFFFFFFFFFFFF", "short"],
        smiles=["CCO", "CCO", "CCO", "bad", "CCO", "CCO", "CCO"],
        precursor_mz=[300.0, 300.0, 300.0, 300.0, 50.0, 300.0, 300.0],
        ionization_mode=["positive", "positive", "positive", "positive", "positive", "", "positive"],
        library=["GNPS", "GNPS", "NIST20", "GNPS", "GNPS", "GNPS", "GNPS"]))
    keep = D.keep_rows(df, searched={"BBBBBBBBBBBBBB"}, valid_smiles=lambda s: s != "bad")
    # A kept; B already searched; C NIST; D bad SMILES; E precursor too low; F no mode; short key
    assert keep.tolist() == [True, False, False, False, False, False, False]
