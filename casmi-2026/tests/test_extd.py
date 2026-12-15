"""12-08 H-EXTLIB: tools/extd.py places Source D matches the way the chain's Stage 7 places Sources A and B."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import extd  # noqa: E402

CAF = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"  # C8H10N4O2, 194.080376
TBR = "Cn1cnc2c1c(=O)[nH]c(=O)n2C"  # theobromine C7H8N4O2, 180.064726
TPH = "Cn1c(=O)c2[nH]cnc2n(C)c1=O"  # theophylline, same formula
H = 1.007276


def test_place_follows_the_chain():
    s, k = ["a", "b", "c", "d"], ["A", "B", "C", "D"]
    assert extd.place(s, k, "c", "C", 0.85) == ["c", "a", "b", "d"]
    assert extd.place(s, k, "a2", "A", 0.85) == s
    assert extd.place(s, k, "x", "X", 0.85) == ["x", "a", "b", "c", "d"]
    assert extd.place(s, k, "c", "C", 0.75) == ["a", "c", "b", "d"]
    assert extd.place(s, k, "b", "B", 0.75) == s
    assert extd.place(s, k, "x", "X", 0.75) == ["a", "x", "b", "c", "d"]
    assert extd.place(s, k, "x", "X", 0.70) == s
    assert extd.place(s, k, "x", "", 0.95) == s
    assert len(extd.place([f"s{i}" for i in range(25)], [f"K{i}" for i in range(25)], "x", "X", 0.9)) == 25


def _peaks(ms):
    return np.array(ms, dtype=float), np.ones(len(ms))


def _tree(tmp_path, with_d=True):
    inp, work = tmp_path / "input", tmp_path / "working"
    comp = inp / "competitions" / "enveda-casmi26-molecule-id-mass-spectra"
    for p in (comp, work):
        p.mkdir(parents=True)
    pk1 = [60.0, 70.0, 80.0, 90.0, 100.0]
    pk2 = [61.0, 71.0, 81.0, 91.0]
    pk5 = [62.0, 72.0, 82.0, 92.0, 102.0]
    rows = [("m1", CAF, pk1), ("m2", TBR, pk2), ("m3", None, pk1), ("m4", CAF, pk1), ("m5", CAF, pk5)]
    precs = {"m1": 194.080376 + H, "m2": 180.064726 + H, "m3": 300.0, "m4": 194.080376 + H + 0.0001, "m5": 194.080376 + H}
    pd.DataFrame(dict(molecule_id=[r[0] for r in rows], ms2_mzs=[r[2] for r in rows],
                      ms2_normalized_intensities=[[1.0] * len(r[2]) for r in rows],
                      precursor_mz=[precs[r[0]] for r in rows], adduct="[M+H]+", ionization_mode="positive")).to_parquet(comp / "test.parquet")
    if with_d:
        dd = inp / "datasets" / "ikeda0516" / "casmi-extlib-d"
        dd.mkdir(parents=True)
        refs = [(CAF, precs["m1"], pk1),                       # m1 and m4: a perfect match
                (TBR, precs["m2"], pk2[:3] + [95.0]),          # m2: 3 of 4 peaks... plus the 4th below
                (CAF, 300.0, pk1),                             # m3: the mass gate rejects it
                (CAF, precs["m5"], pk5[:4] + [200.0, 210.0])]  # m5: 4 pairs over 5 x 6 peaks, cosine 0.73
        refs[1] = (TBR, precs["m2"], pk2 + [95.0])
        meta = pd.DataFrame(dict(smiles=[r[0] for r in refs], inchikey14="XXXXXXXXXXXXXX", precursor_mz=[r[1] for r in refs],
                                 ionization_mode="positive", adduct="", source="t", library="t"))
        meta.to_parquet(dd / "extd_meta.parquet")
        off = np.cumsum([0] + [len(r[2]) for r in refs]).astype(np.int64)
        np.save(dd / "extd_offsets.npy", off)
        np.save(dd / "extd_mz.npy", np.concatenate([r[2] for r in refs]).astype(np.float32))
        np.save(dd / "extd_in.npy", np.ones(int(off[-1]), dtype=np.float32))
    ga = inp / "datasets" / "taeyangg4" / "casmi26-extlib-gnps-full"
    ga.mkdir(parents=True)
    pd.DataFrame(dict(precursor_mz=[precs["m2"]], ionization_mode="positive", normalized_smiles=[TPH], source_library="GNPS",
                      inchikey14="ZFXYFBGIUFBOJW")).to_parquet(ga / "ext_meta.parquet")
    mz = np.zeros((1, 8), dtype=np.float32)
    mz[0, :4] = pk2
    np.save(ga / "ext_mz.npy", mz)
    np.save(ga / "ext_in.npy", (mz > 0).astype(np.float32))
    mbd = inp / "datasets" / "samartalwar" / "casmi-2026-spectral-library-massbankharmonized"
    mbd.mkdir(parents=True)
    pd.DataFrame(dict(smiles=["CCO"], exact_mass=[46.04], ion_mode=["positive"], mzs=[[20.0, 30.0]], intensities=[[1.0, 1.0]],
                      is_casmi_subset=[False])).to_parquet(mbd / "spectra.parquet")
    pd.DataFrame(dict(molecule_id=["m1", "m4"], library_max=[0.3, 0.95])).to_parquet(work / "frozen_candidate_evidence.parquet")
    pd.DataFrame(dict(molecule_id=["m1", "m2", "m3", "m4", "m5"],
                      smiles=["CCO;CCN", "CCC;CCCC", "CCO", "CCO;CCN", "CCO;CCN;CCC"])).to_csv(work / "submission.csv", index=False)
    return inp, work


def test_run_places_only_what_the_chain_would(tmp_path):
    inp, work = _tree(tmp_path)
    msg = extd.run(str(work), str(inp))
    out = pd.read_csv(work / "submission.csv").set_index("molecule_id").smiles
    assert out["m1"] == f"{CAF};CCO;CCN"          # rank 1
    assert out["m2"] == "CCC;CCCC"                  # Source A matches at least as well
    assert out["m3"] == "CCO"                       # mass gate
    assert out["m4"] == "CCO;CCN"                   # library_max shield
    assert out["m5"] == f"CCO;{CAF};CCN;CCC"        # tier 2: rank 2
    assert '"live": 2' in msg and '"shielded": 1' in msg and '"mass_rejected": 1' in msg
    assert (work / "submission_before_post.csv").exists() and (work / "extd_audit.json").exists()


def test_run_without_source_d_raises_and_leaves_the_file(tmp_path):
    inp, work = _tree(tmp_path, with_d=False)
    before = (work / "submission.csv").read_text()
    with pytest.raises(FileNotFoundError):
        extd.run(str(work), str(inp))
    assert (work / "submission.csv").read_text() == before


def test_all_ten_test_adducts_have_a_mass():
    """12-13 Task 2: the data page lists ten adducts; a match through one the table lacked was thrown away by the mass check."""
    ten = {"[M+H]+": 1.007276, "[M+NH4]+": 18.033823, "[M-H2O+H]+": 1.007276 - 18.010565, "[M-2H2O+H]+": 1.007276 - 36.021129,
           "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M-H]-": -1.007276, "[M-H2O-H]-": -1.007276 - 18.010565,
           "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402}
    for a, d in ten.items():
        assert abs(extd.ADDUCT_DELTA[a] - d) < 1e-4, a
