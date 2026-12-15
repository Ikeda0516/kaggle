"""tools/netlib_cell.py: the Kaggle cell of H-NET4 (PLAN.md 12-12)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import libsearch as LS  # noqa: E402
import netlib_cell as L  # noqa: E402
from test_netprop_cell import ANISOLE, CRESOL_O, CRESOL_P, FAMILY, PHENOL, ik14, lists  # noqa: E402

C = L.C


def libraries(tmp_path, analog=PHENOL, pmz=95.0491):
    """train holds one structure whose spectrum equals the question's but whose mass is another"""
    d = tmp_path / "gnps"
    d.mkdir()
    pd.DataFrame(dict(inchikey14=[ik14(ANISOLE)], normalized_smiles=[ANISOLE], ionization_mode=["negative"], precursor_mz=[107.0])).to_parquet(d / "ext_meta.parquet")
    np.save(d / "ext_mz.npy", np.array([[50.0, 60.0, 0.0]], np.float32))
    np.save(d / "ext_in.npy", np.array([[1.0, 1.0, 0.0]], np.float32))
    pd.DataFrame(dict(inchikey14=[ik14(analog), "YYYYYYYYYYYYYY"], normalized_smiles=[analog, None], ionization_mode=["positive"] * 2,
                      precursor_mz=[pmz, 130.0], adduct=["[M+H]+"] * 2, ms2_mzs=[FAMILY, FAMILY], ms2_normalized_intensities=[[1.0] * 7] * 2,
                      ingest_lib=["x", "y"])).to_parquet(tmp_path / "train.parquet")
    pd.DataFrame(dict(inchikey=["ZZZZZZZZZZZZZZ-X"], smiles=["CCO"], ion_mode=["POSITIVE"], precursor_mz=[47.0], adduct=["[M+H]+"],
                      mzs=[[20.0, 30.0]], intensities=[[5.0, 6.0]])).to_parquet(tmp_path / "mb.parquet")
    return dict(train=tmp_path / "train.parquet", mb=tmp_path / "mb.parquet", gnps=d)


def question(tmp_path, pmz=109.0648):
    """one question of o-cresol's mass; the analog's structure decides between its candidates"""
    pd.DataFrame([dict(molecule_id="m0", ms2_mzs=FAMILY, ms2_normalized_intensities=[1.0] * 7, ionization_mode="positive",
                       adduct="[M+H]+", precursor_mz=pmz)]).to_parquet(tmp_path / "test.parquet")
    pd.DataFrame(dict(molecule_id=["m0"], smiles=["C1CCCCC1;" + CRESOL_P + ";" + ANISOLE])).to_csv(tmp_path / "submission.csv", index=False)
    return tmp_path / "submission.csv", tmp_path / "test.parquet"


def test_masses_follow_the_repository_table():
    for a, (shift, mult) in LS.ADDUCTS.items():
        if mult == 1 and a in L._SHIFT:
            assert L.neutral(500.0, a) == pytest.approx(500.0 - shift, abs=1e-6)
    assert L.neutral(500.0, "[M+odd]+") is None
    test_adducts = {"[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+CH2O2-H]-", "[M-2H2O+H]+", "[M-H2O+H]+", "[M+K]+"}
    assert test_adducts <= set(L._SHIFT)


def test_an_analog_pulls_up_the_like_candidate(tmp_path):
    sub, test = question(tmp_path)
    info = L.run(sub, test, libraries(tmp_path), tmp_path / "out.csv", dev="cpu", lam=3.0)
    assert info["with_analogs"] == 1 and info["analogs"] == "on" and info["first_moves"] == 1
    assert lists(tmp_path / "out.csv")["m0"] == [CRESOL_P, ANISOLE, "C1CCCCC1"]


def test_the_same_mass_is_not_an_analog(tmp_path):
    sub, test = question(tmp_path)
    info = L.run(sub, test, libraries(tmp_path, analog=CRESOL_O, pmz=109.0648), tmp_path / "out.csv", dev="cpu")
    assert info["with_analogs"] == 0 and (tmp_path / "out.csv").read_text() == sub.read_text()


def test_late_or_zero_weight_is_plain_netprop(tmp_path):
    sub, test = question(tmp_path)
    libs = libraries(tmp_path)
    C.run(sub, test, libs, tmp_path / "plain.csv")
    for kw in (dict(late=True), dict(lam=0)):
        assert L.run(sub, test, libs, tmp_path / "out.csv", dev="cpu", **kw)["analogs"] == "off"
        assert (tmp_path / "out.csv").read_text() == (tmp_path / "plain.csv").read_text()


def test_a_failing_search_gives_plain_netprop(tmp_path, monkeypatch):
    sub, test = question(tmp_path)
    libs = libraries(tmp_path)
    monkeypatch.setattr(L, "blocks", lambda *a, **k: (_ for _ in ()).throw(OSError("no library")))
    info = L.run(sub, test, libs, tmp_path / "out.csv", dev="cpu")
    C.run(sub, test, libs, tmp_path / "plain.csv")
    assert "no library" in info["analogs"] and (tmp_path / "out.csv").read_text() == (tmp_path / "plain.csv").read_text()


def test_dropping_a_train_library_drops_its_analogs(tmp_path):
    sub, test = question(tmp_path)
    assert L.run(sub, test, libraries(tmp_path), tmp_path / "out.csv", dev="cpu", drop=("x",))["with_analogs"] == 0
