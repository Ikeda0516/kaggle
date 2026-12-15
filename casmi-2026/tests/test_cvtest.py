"""tools/cvtest.py (11-16): Trust CV queries written in the competition's file format (for running a whole public pipeline in the box),
and the scoring of the submission.csv that comes back (untrusted data)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cvtest as T


def test_ids_are_stable_unique_and_in_the_competitions_form():
    keys = [f"KEY{i:011d}" for i in range(3000)]
    ids = T.mol_ids(keys)
    assert len(set(ids.values())) == 3000 and all(
        len(v) == 8 and v.startswith("m_") for v in ids.values()
    )
    assert (
        T.mol_ids(keys[:10]) == {k: ids[k] for k in keys[:10]}
        or len(T.mol_ids(keys[:10])) == 10
    )  # same salt -> same id unless a collision moved one
    assert T.mol_ids(keys, salt="other") != ids
    assert (
        T.spec_id("zen:12") == T.spec_id("zen:12") != T.spec_id("zen:13")
        and T.spec_id("x").startswith("s_")
        and len(T.spec_id("x")) == 10
    )


def test_mz_correction_only_in_positive_mode():
    mz, pr = T.corrected([100.0, 200.12346], 300.5, True)
    assert (
        mz == [99.9995, 200.1229] and pr == 300.4995
    )  # -0.000548 Da, 4 decimals like the competition's files
    mz, pr = T.corrected([100.0, 200.12346], 300.5, False)
    assert mz == [100.0, 200.1235] and pr == 300.5


def zen_frame():
    return pd.DataFrame(
        {
            "title": ["z1", "z2", "z3"],
            "pepmass": ["328.214025", "326.198845", "328.2"],
            "adduct": ["[M+H]+", "[M-H]-", "[M+H]+"],
            "ionmode": ["ESI Positive", "ESI Negative", "ESI Positive"],
            "collision_energies": ["20,40,60", "-40", "nan"],
            "mzs": [["65.039921", "66.034551"], ["20.072274"], ["50.0"]],
            "intensities": [["10.0", "40.0"], ["7.0"], ["3"]],
            "smiles": ["CCO", "CCO", "CCN"],
        },
        index=[5, 9, 11],
    )


def test_rows_from_zenodo_follow_the_train_files_conversion():
    out = T.from_zenodo_rows(
        zen_frame(), {5: "m_aaaaaa", 9: "m_aaaaaa", 11: "m_bbbbbb"}
    )
    assert list(out.columns) == T.TEST_COLS and len(out) == 3
    a, b, c = out.iloc[0], out.iloc[1], out.iloc[2]
    assert (
        a.molecule_id == "m_aaaaaa"
        and a.spectrum_id == T.spec_id("zen:5")
        and a.instrument_type == "timsTOF"
        and a.ionization_mode == "positive"
    )
    assert (
        list(a.ms2_mzs) == [65.0394, 66.034]
        and list(a.ms2_normalized_intensities) == [0.25, 1.0]
        and a.base_peak_intensity == 40.0
    )
    assert (
        a.precursor_mz == 328.2135
        and list(a.collision_energy_ev) == [20.0, 40.0, 60.0]
        and a.collision_energy_orig == "20,40,60"
        and a.collision_energy_orig_units == "eV"
    )
    assert (
        b.ionization_mode == "negative"
        and list(b.ms2_mzs) == [20.0723]
        and b.precursor_mz == 326.1988
        and list(b.collision_energy_ev) == [40.0]
        and b.collision_energy_orig == "-40"
    )
    assert len(c.collision_energy_ev) == 0 and c.collision_energy_orig is None


def train_frame():
    return pd.DataFrame(
        {
            "ingest_lib": ["enveda-np-examples", "gnps"],
            "normalized_smiles": ["CCO", "CCN"],
            "ionization_mode": ["positive", "negative"],
            "instrument_type": ["timsTOF", "qtof"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "precursor_mz": [47.0491, 44.05],
            "ms2_mzs": [[20.0, 30.00051], [15.0]],
            "ms2_normalized_intensities": [[0.5, 1.0], [1.0]],
            "base_peak_intensity": [123.0, 5.0],
            "collision_energy_ev": [[20.0], []],
            "collision_energy_orig": ["20", None],
            "collision_energy_orig_units": ["eV", None],
        },
        index=[100, 200],
    )


def test_rows_from_train_keep_the_columns_and_correct_positive_mode():
    out = T.from_train_rows(train_frame(), {100: "m_cccccc", 200: "m_dddddd"})
    assert list(out.columns) == T.TEST_COLS
    a, b = out.iloc[0], out.iloc[1]
    assert (
        a.spectrum_id == T.spec_id("train:100")
        and list(a.ms2_mzs) == [19.9995, 30.0]
        and a.precursor_mz == 47.0486
        and a.base_peak_intensity == 123.0
    )
    assert (
        list(b.ms2_mzs) == [15.0]
        and b.precursor_mz == 44.05
        and b.instrument_type == "qtof"
    )


def test_written_test_file_has_the_competitions_schema(tmp_path):
    df = pd.concat(
        [
            T.from_zenodo_rows(
                zen_frame(), {5: "m_aaaaaa", 9: "m_aaaaaa", 11: "m_bbbbbb"}
            ),
            T.from_train_rows(
                train_frame(), {100: "m_cccccc", 200: "m_dddddd"}
            ),
        ]
    )
    T.write_test(df, tmp_path)
    s = pq.read_schema(tmp_path / "test.parquet")
    assert (
        s.names == T.TEST_COLS
        and s.field("ms2_mzs").type == pa.list_(pa.float64())
        and s.field("collision_energy_ev").type == pa.list_(pa.float64())
    )
    assert (
        s.field("molecule_id").type == pa.large_string()
        and s.field("precursor_mz").type == pa.float64()
    )
    back = pd.read_parquet(tmp_path / "test.parquet")
    assert len(back) == 5 and back.molecule_id.is_monotonic_increasing
    sub = pd.read_csv(tmp_path / "sample_submission.csv")
    assert (
        list(sub.columns) == ["molecule_id", "smiles"]
        and len(sub) == 4
        and sub.smiles.iloc[0].count(";") == 24
    )


def test_train_copy_without_a_library(tmp_path):
    t = pa.Table.from_pandas(train_frame().reset_index(drop=True))
    pq.write_table(t, tmp_path / "train.parquet", row_group_size=1)
    n = T.copy_train_without(
        tmp_path / "train.parquet",
        tmp_path / "out.parquet",
        drop_libs=("enveda-np-examples",),
    )
    back = pq.read_table(tmp_path / "out.parquet")
    assert (
        n == 1
        and back.num_rows == 1
        and back.column("ingest_lib").to_pylist() == ["gnps"]
        and back.schema.equals(pq.read_schema(tmp_path / "train.parquet"))
    )


def test_train_copy_can_also_drop_rows_by_a_mask(tmp_path):
    f = pd.concat([train_frame()] * 3).reset_index(drop=True)
    t = pa.Table.from_pandas(f)
    pq.write_table(t, tmp_path / "train.parquet", row_group_size=2)
    libs = f.ingest_lib.tolist()
    mask = np.zeros(len(f), bool)
    mask[[i for i, x in enumerate(libs) if x == "gnps"][1]] = (
        True  # the 2nd gnps row, in another row group
    )
    n = T.copy_train_without(
        tmp_path / "train.parquet",
        tmp_path / "out.parquet",
        drop_libs=("enveda-np-examples",),
        drop_mask=mask,
    )
    assert n == libs.count("gnps") - 1 and set(
        pq.read_table(tmp_path / "out.parquet")
        .column("ingest_lib")
        .to_pylist()
    ) == {"gnps"}
    with pytest.raises(AssertionError):
        T.copy_train_without(
            tmp_path / "train.parquet",
            tmp_path / "o2.parquet",
            drop_mask=mask[:-1],
        )


def test_a_half_is_a_fixed_even_split():
    ks = [f"K{i:03d}" for i in range(250)]
    h = T.a_half(ks, 0)
    assert (
        sorted(h) == ks
        and sum(h.values()) == 125
        and h == T.a_half(ks[::-1], 0)
        and h != T.a_half(ks, 1)
    )


def test_sample_c_takes_both_classes_by_seed():
    sc = pd.DataFrame(
        {
            "ik14c": [f"K{i:03d}" for i in range(100)],
            "has_cid": [i % 2 == 0 for i in range(100)],
        }
    )
    a = T.sample_c(sc, 10, 20, seed=0)
    b = T.sample_c(sc, 10, 20, seed=0)
    assert (
        a.equals(b)
        and (a.set == "C2").sum() == 10
        and (a.set == "C3").sum() == 20
        and a.ik14c.is_unique
    )
    assert set(a[a.set == "C2"].ik14c) <= set(sc[sc.has_cid].ik14c) and set(
        a[a.set == "C3"].ik14c
    ) <= set(sc[~sc.has_cid].ik14c)
    assert (
        len(T.sample_c(sc, 500, 500, seed=0)) == 100
    )  # more than there is: all of them


def test_score_reads_a_hostile_submission_as_data(tmp_path):
    ans = pd.DataFrame(
        {
            "molecule_id": ["m_1", "m_2", "m_3"],
            "set": ["A", "C2", "C3"],
            "smiles": ["CCO", "c1ccccc1", "CCN"],
        }
    )
    (tmp_path / "s.csv").write_text(
        'molecule_id,smiles\nm_1,CC(=O)O;OCC\nm_2,"=cmd|x;c1ccccc1"\nm_9,CCO\nm_1,CCO\n'
        + "m_3,"
        + ";".join(["CCC"] * 30 + ["CCN"])
        + "\n"
    )
    r = T.score(tmp_path / "s.csv", ans).set_index("molecule_id")
    assert (
        r.rr["m_1"] == 0.5
    )  # the first row of a molecule counts; OCC is ethanol
    assert (
        r.rr["m_2"] == 0.5 and r.rr["m_3"] == 0.0 and len(r) == 3
    )  # guesses after the 25th are not read; unknown ids are ignored
    assert (
        T.score(tmp_path / "nosuch.csv", ans).rr.sum() == 0.0
    )  # no file: every molecule scores 0
    (tmp_path / "big.csv").write_bytes(b"molecule_id,smiles\n" + b"x" * 1000)
    with pytest.raises(ValueError):
        T.score(tmp_path / "big.csv", ans, max_bytes=100)
