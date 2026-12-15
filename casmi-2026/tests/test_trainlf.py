"""11-27 Trust CV v3: tools/trainlf.py drops the CV queries' library rows and the hidden CV answers' rows from the competition train."""

import sys
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import trainlf as T


def test_drop_mask_libs_and_keys():
    lib = pd.Series(["gnps", "enveda-np-examples", "massbank", "gnps"])
    key = pd.Series(["AAA", "BBB", "CCC", "DDD"])
    assert T.drop_mask(lib, key, {"CCC"}).tolist() == [
        False,
        True,
        True,
        False,
    ]


def test_build_writes_the_filtered_train_and_copies_the_rest(tmp_path):
    comp = tmp_path / "comp"
    comp.mkdir()
    pq.write_table(
        pa.table(
            dict(
                ingest_lib=["gnps", "enveda-np-examples", "massbank", "riken"],
                inchikey14=[
                    "LFQSCWFLJHTTHZ",
                    "XXXXXXXXXXXXXX",
                    "QSZPJKFZJWOWPK",
                    "OKKJLVBELUTLKV",
                ],
                ms2_mzs=[[1.0], [2.0], [3.0], [4.0]],
            )
        ),
        comp / "train.parquet",
        row_group_size=2,
    )
    (comp / "test.parquet").write_bytes(b"t")
    (comp / "sample_submission.csv").write_text("s")
    ans = tmp_path / "ans.parquet"
    pd.DataFrame(
        dict(
            molecule_id=["a", "b", "c"],
            set=["A1", "A2", "C3"],
            ik14c=["LFQSCWFLJHTTHZ", "QSZPJKFZJWOWPK", "ZZZZZZZZZZZZZZ"],
            smiles=["CCO", "CC(O)C", "C"],
        )
    ).to_parquet(ans)
    out = tmp_path / "out"
    n = T.build(comp / "train.parquet", [ans], out)
    t = pq.read_table(out / "train.parquet").to_pandas()
    assert t.inchikey14.tolist() == [
        "LFQSCWFLJHTTHZ",
        "OKKJLVBELUTLKV",
    ] and n == dict(rows_in=4, rows_out=2, dropped_lib=1, dropped_keys=1)
    assert (out / "test.parquet").read_bytes() == b"t" and (
        out / "sample_submission.csv"
    ).read_text() == "s"
