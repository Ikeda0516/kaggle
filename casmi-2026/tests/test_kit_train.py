"""11-27 Trust CV v3: tools/kit_train.py stages the public scorer kit (alias fix) and builds the v80 recipe's config."""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kit_train as K


def test_stage_kit_copies_and_applies_the_alias_fix(tmp_path):
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "prepare.py").write_text(
        "ALIASES={'smiles':['smiles','canonical_smiles'],'mzs':['ms2_mzs']}\n"
    )
    (kit / "train.py").write_text("x=1\n")
    st = tmp_path / "stage"
    assert K.stage_kit(kit, st) is True
    assert (
        "'normalized_smiles'" in (st / "prepare.py").read_text()
        and (st / "train.py").read_text() == "x=1\n"
    )
    assert (
        "'normalized_smiles'" not in (kit / "prepare.py").read_text()
    )  # the kit itself is untouched
    assert (
        K.stage_kit(st, tmp_path / "stage2") is False
    )  # already fixed: no second patch


def test_make_cfg_is_the_kit_config_with_paths_epochs_budgets():
    kc = dict(
        seed=1,
        epochs=16,
        holdout_hours=3.0,
        refit_hours=3.0,
        refit_full=True,
        external_paths=["x"],
        train_path="old",
        work="w0",
        output="o0",
    )
    c = K.make_cfg(kc, "/t/train.parquet", "/w", "/o", 80, 5.0, 6.0)
    assert c == dict(
        seed=1,
        epochs=80,
        holdout_hours=5.0,
        refit_hours=6.0,
        refit_full=True,
        external_paths=[],
        train_path="/t/train.parquet",
        work="/w",
        output="/o",
    )
    assert kc["epochs"] == 16  # not modified in place


def test_filtered_batches_drop_query_libs_and_keys():
    import pandas as pd

    def batches(path):
        yield pd.DataFrame(
            dict(
                ingest_lib=["gnps", "enveda-np-examples", "riken"],
                inchikey14=["AAA", "BBB", "CCC"],
                x=[1, 2, 3],
            )
        )
        yield pd.DataFrame(
            dict(ingest_lib=["gnps"], inchikey14=["CCC"], x=[4])
        )

    f = K.filtered(batches, dict(libs=["enveda-np-examples"], keys=["CCC"]))
    out = list(f("p"))
    assert [b.x.tolist() for b in out] == [[1], []]
    assert K.filtered(batches, None) is batches


def test_drop_spec_reads_json(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps(dict(libs=["a"], keys=["K1", "K2"])))
    d = K.load_drop(str(p))
    assert d["libs"] == ["a"] and d["keys"] == {"K1", "K2"}
    assert K.load_drop(None) is None
