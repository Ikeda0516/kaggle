"""11-25 E-32+ np3 clean (exp/2026-11-25/clean_np3.py): drop library spectra the hidden test cannot contain (bad precursor, adduct of the
other polarity, precursor that does not fit the structure, mass outside 157-1159 Da), then molecules with no spectrum left."""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "exp" / "2026-11-25")
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import clean_np3 as C

M = 180.063388  # glucose C6H12O6
H = 1.007276


def test_spectrum_checks():
    assert C.ok_spectrum(
        M + H - 0.000548, "[M+H]+", "positive", M
    )  # the np3 m/z shift is inside the tolerance
    assert not C.ok_spectrum(
        -0.0005, "[M+H]+", "positive", M
    )  # missing precursor
    assert not C.ok_spectrum(
        M + 46.005479 - H, "[M+CH2O2-H]-", "positive", M
    )  # negative adduct in a positive file
    assert not C.ok_spectrum(
        2 * M + H, "[M+H]+", "positive", M
    )  # a dimer / another ion
    assert C.ok_spectrum(M - H, "[M-H]-", "negative", M) and C.ok_spectrum(
        M + 22.989218, "[M+Na]+", "positive", M
    )
    assert not C.ok_mass(1347.0) and not C.ok_mass(120.0) and C.ok_mass(M)


def test_clean_drops_spectra_then_empty_molecules():
    te = pd.DataFrame(
        dict(
            molecule_id=["a", "a", "b", "c"],
            spectrum_id=["1", "2", "3", "4"],
            adduct=["[M+H]+"] * 4,
            ionization_mode=["positive"] * 4,
            precursor_mz=[M + H, -0.0005, -0.0005, 1300.0 + H],
        )
    )
    ans = pd.DataFrame(
        dict(molecule_id=["a", "b", "c"], smiles=["OCC1OC(O)C(O)C(O)C1O"] * 3)
    )
    mass = {"a": M, "b": M, "c": 1300.0}
    t2, a2 = C.clean(te, ans, mass)
    assert t2.spectrum_id.tolist() == ["1"] and a2.molecule_id.tolist() == [
        "a"
    ]
