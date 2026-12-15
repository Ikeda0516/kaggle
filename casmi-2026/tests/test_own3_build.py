import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]


def load(p, name):
    s = importlib.util.spec_from_file_location(name, R / p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_drop_marks_only_the_answers_spectra():
    B = load("exp/2026-12-12/build_boxclean.py", "build_boxclean")
    meta = dict(struct=np.array([0, 1, 1, 2]), adduct=np.array([0, 0, 4, 6], np.int8), ce=np.zeros(4))
    out, n = B.drop(meta, ["AA", "BB", "CC"], {"BB", "ZZ"})
    assert n == 2 and out["adduct"].tolist() == [0, -1, -1, 6]
    assert meta["adduct"].tolist() == [0, 0, 4, 6]  # the input is not changed
    assert out["adduct"].dtype == np.int8


def test_allowed_rows_reads_the_extra_keys(tmp_path, monkeypatch):
    sys.path.insert(0, str(R / "tools"))
    import fprank as P

    class Data:
        queries = {"A": pd.DataFrame(dict(ik14c=["AA"])), "B": pd.DataFrame(dict(ik14c=["BB"]))}

    db = dict(key=np.array(["AA", "BB", "CC", "DD"]))
    monkeypatch.setattr(P, "D", str(tmp_path))
    monkeypatch.setattr(P.F, "val_struct", lambda k: np.zeros(len(k), bool))
    assert P.allowed_rows(Data, db).tolist() == [False, False, True, True]
    (tmp_path / "cv").mkdir()
    (tmp_path / "cv/excl_keys.txt").write_text("CC\nZZ\n")
    assert P.allowed_rows(Data, db).tolist() == [False, False, False, True]
