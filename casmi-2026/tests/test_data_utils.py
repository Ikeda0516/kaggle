"""Phase 2 of H-TOOLING: src/casmi/data (Polars and DuckDB)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("duckdb")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from casmi.data import duck, folds, io, keys  # noqa: E402  (src layout)

NP = "enveda-np-examples"
# Two tautomers of one molecule: different raw keys, one metric key.
ENOL, KETO = "OC1=CCCCC1", "O=C1CCCCC1"


@pytest.fixture
def table(tmp_path):
    rng = np.random.default_rng(0)
    n, libs = 600, ["gnps", "mona", "enveda-180", "riken"]
    ids = rng.integers(0, 150, n)
    t = pd.DataFrame(
        {
            "ingest_lib": [libs[i] for i in rng.integers(0, 4, n)],
            "normalized_smiles": [f"S{i}" for i in ids],
            "inchikey14": [f"K{i:013d}" for i in ids],
            "ik14c": [f"C{i // 2:013d}" for i in ids],
            "precursor_mz": rng.uniform(100, 900, n),
            "num_peaks": rng.integers(1, 200, n),
        }
    )
    t.loc[t.index % 60 == 0, "ingest_lib"] = NP
    f = tmp_path / "t.parquet"
    pq.write_table(pa.Table.from_pandas(t), f, row_group_size=200)
    return t, f


def test_scan_reads_only_the_columns_asked_for(table):
    t, f = table
    out = io.scan(f, ["ik14c", "num_peaks"]).collect()
    assert out.columns == ["ik14c", "num_peaks"]
    assert out["num_peaks"].to_list() == t.num_peaks.tolist()
    with pytest.raises(KeyError):
        io.scan(f, ["nothing"])


def test_row_groups_match_pyarrow(table):
    _, f = table
    ref = pq.ParquetFile(f)
    assert io.n_row_groups(f) == ref.num_row_groups == 3
    got = io.row_group(f, 1, ["normalized_smiles", "precursor_mz"])
    want = ref.read_row_group(1, ["normalized_smiles", "precursor_mz"])
    assert got.to_pandas().equals(want.to_pandas())


def test_folds_do_not_depend_on_order_or_process(table):
    t, _ = table
    a = folds.assign(pl.from_pandas(t), n=5, seed=3)
    b = folds.assign(pl.from_pandas(t.sample(frac=1, random_state=1)), 5, 3)
    m = dict(zip(a["ik14c"], a["fold"], strict=True))
    assert m == dict(zip(b["ik14c"], b["fold"], strict=True))
    key = t.ik14c.iloc[1]
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "from casmi.data import folds; "
        f"print(folds.fold_of({key!r}, 5, 3))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO,
        env={"PYTHONHASHSEED": "77", "PATH": "/usr/bin:/bin"},
    )
    assert out.stdout.strip() == str(folds.fold_of(key, 5, 3))
    assert {folds.fold_of(f"k{i}", 5, 3) for i in range(99)} == set(range(5))
    c = folds.assign(pl.from_pandas(t), n=5, seed=4)
    assert a["fold"].to_list() != c["fold"].to_list()


def test_one_structure_never_spans_two_folds(table):
    t, _ = table
    out = folds.assign(pl.from_pandas(t), n=5, seed=0)
    folds.leak_check(out)
    per_raw = out.group_by("inchikey14").agg(pl.col("fold").n_unique())
    assert per_raw["fold"].max() == 1


def test_leak_check_finds_tautomers_split_by_the_raw_key(table):
    t, _ = table
    # Folds by the raw key: two raw keys share one metric key.
    raw = pl.from_pandas(t).with_columns(
        pl.col("inchikey14")
        .map_elements(lambda k: int(k[1:]) % 5, return_dtype=pl.Int64)
        .alias("fold")
    )
    with pytest.raises(folds.LeakError):
        folds.leak_check(raw)
    folds.leak_check(raw, key="inchikey14")


def test_leak_check_refuses_missing_keys_and_folds(table):
    t, _ = table
    out = folds.assign(pl.from_pandas(t), n=5, seed=0)
    for col in ("ik14c", "fold"):
        bad = out.with_columns(
            pl.when(pl.int_range(pl.len()) == 7)
            .then(None)
            .otherwise(pl.col(col))
            .alias(col)
        )
        with pytest.raises(folds.LeakError):
            folds.leak_check(bad)
    empty = out.with_columns(pl.lit("").alias("ik14c"))
    with pytest.raises(folds.LeakError):
        folds.leak_check(empty)


@pytest.mark.parametrize("how, value", [("exclude", -1), ("own", 5)])
def test_np_examples_move_with_all_spectra_of_their_structures(
    table, how, value
):
    t, _ = table
    out = folds.assign(pl.from_pandas(t), 5, 0, np_examples=how)
    held = set(t.loc[t.ingest_lib == NP, "ik14c"])
    inside = out.filter(pl.col("ik14c").is_in(list(held)))
    assert set(inside["fold"]) == {value}
    assert inside.filter(pl.col("ingest_lib") != NP).height > 0
    rest = out.filter(~pl.col("ik14c").is_in(list(held)))
    assert set(rest["fold"]) == set(range(5))
    folds.leak_check(out)
    with pytest.raises(ValueError):
        folds.assign(pl.from_pandas(t), 5, 0, np_examples="keep")


def test_train_and_valid_never_share_a_key_or_an_excluded_row(table):
    t, _ = table
    out = folds.assign(pl.from_pandas(t), 5, 0, np_examples="exclude")
    for k in range(5):
        tr, va = folds.split(out, k)
        assert not set(tr["ik14c"]) & set(va["ik14c"])
        assert -1 not in set(tr["fold"]) | set(va["fold"])
        assert va.height > 0
    with pytest.raises(ValueError):
        folds.split(out, 5)


def test_keys_join_the_canonical_table(tmp_path):
    canon = pl.DataFrame(
        {
            "normalized_smiles": ["A", "B"],
            "inchikey14": ["RA", "RB"],
            "ik14c": ["CA", "CA"],
        }
    )
    df = pl.DataFrame({"normalized_smiles": ["B", "A", "B"], "x": [1, 2, 3]})
    out = keys.add_key(df, canon)
    assert out["ik14c"].to_list() == ["CA"] * 3
    assert out["x"].to_list() == [1, 2, 3]
    extra = pl.DataFrame({"normalized_smiles": ["A", "Z"]})
    with pytest.raises(KeyError):
        keys.add_key(extra, canon)
    with pytest.raises(ValueError):
        keys.add_key(df, pl.concat([canon, canon]))


def test_missing_keys_are_computed_by_the_metric():
    canon = pl.DataFrame(
        {
            "normalized_smiles": ["CCO"],
            "inchikey14": ["x"],
            "ik14c": ["LFQSCWFLJHTTHZ"],
        }
    )
    df = pl.DataFrame({"normalized_smiles": ["CCO", ENOL, KETO]})
    out = keys.add_key(df, canon, missing="compute")["ik14c"].to_list()
    assert out[0] == "LFQSCWFLJHTTHZ"
    assert out[1] == out[2] and len(out[1]) == 14
    bad = pl.DataFrame({"normalized_smiles": ["not a smiles"]})
    with pytest.raises(KeyError):
        keys.add_key(bad, canon, missing="compute")


def test_duck_matches_pandas(table, tmp_path):
    t, f = table
    with duck.connect(tmp=tmp_path / "duck") as con:
        got = duck.query(
            con,
            "select ingest_lib, count(*) n, avg(precursor_mz) mz "
            "from read_parquet(?) group by 1 order by 1",
            [str(f)],
        ).to_pandas()
    want = (
        t.groupby("ingest_lib")
        .agg(n=("ik14c", "size"), mz=("precursor_mz", "mean"))
        .reset_index()
    )
    assert got.ingest_lib.tolist() == want.ingest_lib.tolist()
    assert got.n.tolist() == want.n.tolist()
    np.testing.assert_allclose(got.mz, want.mz)


def test_duck_limits_are_set_and_the_temporary_files_go(tmp_path):
    d = tmp_path / "duck"
    with duck.connect(memory="1GB", threads=2, tmp=d) as con:
        cfg = dict(
            con.execute(
                "select name, value from duckdb_settings() where name in "
                "('temp_directory', 'threads', 'memory_limit', "
                "'max_temp_directory_size')"
            ).fetchall()
        )
        inner = Path(cfg["temp_directory"])
        assert inner.parent == d and cfg["threads"] == "2"
        assert "GiB" in cfg["max_temp_directory_size"]
        (inner / "spill.tmp").write_text("x")
    assert not inner.exists()


def test_duck_default_place_is_on_the_data_disk():
    assert str(duck.TMP).startswith("/home/yuma/kg/casmi/work/")
    for bad in ("/mnt/c/x", "/mnt/d/x", str(REPO / "x")):
        with pytest.raises(ValueError):
            with duck.connect(tmp=Path(bad)):
                pass


def test_polars_group_counts_match_pandas(table):
    t, f = table
    got = (
        io.scan(f, ["ingest_lib", "ik14c"])
        .group_by("ingest_lib")
        .agg(pl.col("ik14c").n_unique().alias("n"))
        .sort("ingest_lib")
        .collect()
    )
    want = t.groupby("ingest_lib").ik14c.nunique()
    assert got["n"].to_list() == want.tolist()
