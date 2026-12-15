"""Tests for tools/netprop_cell.py: the Kaggle cell of H-NET3 (PLAN.md 12-11 14:27)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import netprop_cell as C  # noqa: E402

PHENOL = "Oc1ccccc1"
CRESOL_O = "Cc1ccccc1O"
CRESOL_P = "Cc1ccc(O)cc1"
ANISOLE = "COc1ccccc1"
FAMILY = [float(x) for x in range(41, 111, 10)]  # seven shared fragments, so a GNPS edge needs no shift


def ik14(smi):
    from rdkit import Chem

    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]


def write_inputs(tmp_path, lib_hit=False):
    """Three questions: m0 and m1 are one family (same fragments), m2 stands alone."""
    rows = [
        dict(molecule_id="m0", spectrum_id="s0", ms2_mzs=FAMILY, ms2_normalized_intensities=[1.0] * 7,
             ionization_mode="positive", adduct="[M+H]+", precursor_mz=200.0),
        dict(molecule_id="m1", spectrum_id="s1", ms2_mzs=FAMILY + [150.0], ms2_normalized_intensities=[1.0] * 8,
             ionization_mode="positive", adduct="[M+H]+", precursor_mz=214.0),
        dict(molecule_id="m2", spectrum_id="s2", ms2_mzs=[55.0, 77.0], ms2_normalized_intensities=[1.0, 1.0],
             ionization_mode="positive", adduct="[M+H]+", precursor_mz=180.0),
    ]
    test = tmp_path / "test.parquet"
    pd.DataFrame(rows).to_parquet(test)
    # m0's first guess is anisole; its second guess, o-cresol, is the neighbour m1's first guess
    sub = tmp_path / "submission.csv"
    pd.DataFrame(dict(molecule_id=["m0", "m1", "m2"],
                      smiles=[f"{ANISOLE};{CRESOL_O};{CRESOL_P}", f"{CRESOL_O};{PHENOL}", f"{PHENOL};{ANISOLE}"])).to_csv(sub, index=False)
    lib = pd.DataFrame(dict(inchikey14=[ik14(ANISOLE) if lib_hit else "XXXXXXXXXXXXXX"], adduct=["[M+H]+"],
                            ionization_mode=["positive"], ms2_mzs=[FAMILY], ms2_normalized_intensities=[[1.0] * 7],
                            ingest_lib=["x"]))
    train = tmp_path / "train.parquet"
    lib.to_parquet(train)
    return sub, test, dict(train=train)


def lists(path):
    t = pd.read_csv(path)
    return dict(zip(t.molecule_id, (s.split(";") for s in t.smiles), strict=True))


def test_family_member_pulls_up_the_shared_guess(tmp_path):
    sub, test, libs = write_inputs(tmp_path)
    out = tmp_path / "out.csv"
    info = C.run(sub, test, libs, out)
    new = lists(out)
    assert new["m0"] == [CRESOL_O, ANISOLE, CRESOL_P]  # 1/2 + 2 * 1.0 beats 1/1 + 2 * tanimoto(anisole, o-cresol)
    assert new["m1"][0] == CRESOL_O
    assert new["m2"] == [PHENOL, ANISOLE]  # no neighbour, no change
    assert info["moved"] >= 1 and info["shielded"] == 0


def test_a_library_hit_on_the_first_guess_shields_the_whole_list(tmp_path):
    sub, test, libs = write_inputs(tmp_path, lib_hit=True)
    out = tmp_path / "out.csv"
    info = C.run(sub, test, libs, out)
    assert lists(out)["m0"] == [ANISOLE, CRESOL_O, CRESOL_P]
    assert info["shielded"] == 1


def test_the_molecule_filter_limits_the_network(tmp_path):
    sub, test, libs = write_inputs(tmp_path)
    out = tmp_path / "out.csv"
    C.run(sub, test, libs, out, mols=["m0", "m2"])  # without m1, m0 has no neighbour
    assert lists(out)["m0"] == [ANISOLE, CRESOL_O, CRESOL_P]


def test_safe_run_leaves_the_file_alone_on_error(tmp_path):
    sub, test, libs = write_inputs(tmp_path)
    before = sub.read_text()
    info = C.safe_run(sub, tmp_path / "missing.parquet", libs)
    assert sub.read_text() == before
    assert "error" in info


def test_safe_run_writes_in_place(tmp_path):
    sub, test, libs = write_inputs(tmp_path)
    info = C.safe_run(sub, test, libs)
    assert "error" not in info
    assert lists(sub)["m0"][0] == CRESOL_O
    assert len(pd.read_csv(sub)) == 3


def test_matches_the_box_functions():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
    import netprop as N

    a = C.prep([50.0, 80.0, 120.0], [1.0, 1.0, 1.0], 200.0)
    b = C.prep([50.0, 94.016, 134.016], [1.0, 1.0, 1.0], 214.016)
    assert C.modcos(a, b, with_n=True) == N.modcos(N.prep([50.0, 80.0, 120.0], [1.0, 1.0, 1.0], 200.0),
                                                   N.prep([50.0, 94.016, 134.016], [1.0, 1.0, 1.0], 214.016), with_n=True)
    cons = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    assert C.rerank(6, cons, 1.0, 3) == N.rerank(6, cons, 1.0, 3, False)
    x, y = frozenset({1, 2}), frozenset({2, 3})
    assert C.consensus([x, y], [(0.9, [x])], 1) == pytest.approx(list(N.consensus([x, y], [(0.9, [x])], 1)))


def test_kaggle_paths_find_the_inputs_by_name(tmp_path):
    for rel in ("competitions/enveda-casmi26-molecule-id-mass-spectra/test.parquet",
                "competitions/enveda-casmi26-molecule-id-mass-spectra/train.parquet",
                "datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized/spectra.parquet",
                "datasets/taeyangg4/casmi26-extlib-gnps-full/ext_meta.parquet",
                "datasets/takumuhata/casmi26-extlib/ext_meta.parquet",
                "datasets/someone/other/train.parquet"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    test, libs = C.kaggle_paths(str(tmp_path))
    assert test.endswith("enveda-casmi26-molecule-id-mass-spectra/test.parquet")
    assert libs["train"].endswith("enveda-casmi26-molecule-id-mass-spectra/train.parquet")
    assert libs["gnps"].endswith("casmi26-extlib-gnps-full")  # never takumuhata's shorter casmi26-extlib
    assert libs["mb"].endswith("massbankharmonized/spectra.parquet")
    assert set(libs) == {"train", "mb", "gnps"}  # 15:14: extlib is not used (attaching it swaps the chain's Stage 7 library)
    test, libs = C.kaggle_paths(str(tmp_path / "datasets"))
    assert test is None and libs["train"] is None


def test_drop_ignores_the_named_train_libraries(tmp_path):
    sub, test, libs = write_inputs(tmp_path, lib_hit=True)
    out = tmp_path / "out.csv"
    info = C.run(sub, test, libs, out, drop=("x",))  # the only library spectrum comes from ingest_lib "x"
    assert info["shielded"] == 0
    assert lists(out)["m0"][0] == CRESOL_O


def test_the_rewritten_file_keeps_plain_newlines(tmp_path):
    sub, test, libs = write_inputs(tmp_path)
    C.safe_run(sub, test, libs)
    assert b"\r\n" not in sub.read_bytes()


def test_train_refs_read_by_row_group_match_a_full_read(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(0)
    keys = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]
    rows = []
    for i in range(400):
        k = keys[int(rng.integers(0, 3))]
        mz = sorted(float(x) for x in rng.uniform(50, 300, 5))
        rows.append(dict(inchikey14=k, ionization_mode="positive" if i % 3 else "negative", ms2_mzs=mz,
                         ms2_normalized_intensities=[float(x) for x in rng.uniform(0.1, 1, 5)],
                         ingest_lib="drop_me" if i % 7 == 0 else "keep"))
    p = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), p, row_group_size=37)
    want = {"AAAAAAAAAAAAAA", "CCCCCCCCCCCCCC"}
    for drop in ((), ("drop_me",)):
        got = C.library_refs(dict(train=p), want, per_lib=60, drop=drop)
        exp, count = {}, {}
        for r in rows:
            if r["inchikey14"] not in want or r["ingest_lib"] in drop or count.get(r["inchikey14"], 0) >= 60:
                continue
            count[r["inchikey14"]] = count.get(r["inchikey14"], 0) + 1
            exp.setdefault(r["inchikey14"], []).append((r["ionization_mode"], C._vec(r["ms2_mzs"], r["ms2_normalized_intensities"])))
        assert got == exp


def test_none_peaks_do_not_skip_the_cell(tmp_path):
    sub, test, libs = write_inputs(tmp_path)
    t = pd.read_parquet(test)
    extra = dict(molecule_id="m2", spectrum_id="s3", ms2_mzs=None, ms2_normalized_intensities=None,
                 ionization_mode="positive", adduct="[M+H]+", precursor_mz=180.0)
    pd.concat([t, pd.DataFrame([extra])], ignore_index=True).to_parquet(test)
    out = tmp_path / "out.csv"
    C.run(sub, test, libs, out)
    assert lists(out)["m0"][0] == CRESOL_O


def test_unchanged_rows_are_written_back_as_they_were(tmp_path):
    sub, test, libs = write_inputs(tmp_path)
    t = pd.read_csv(sub)
    t.loc[t.molecule_id == "m2", "smiles"] = f"{PHENOL}; ;{ANISOLE} "
    t.to_csv(sub, index=False)
    out = tmp_path / "out.csv"
    C.run(sub, test, libs, out)
    a = sub.read_text().splitlines()
    b = out.read_text().splitlines()
    assert a[0] == b[0] and a[3] == b[3]  # the header and m2 (no neighbour) are untouched
    assert a[1] != b[1]  # m0 moved
