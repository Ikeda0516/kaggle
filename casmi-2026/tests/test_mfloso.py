"""12-08 H-MFLOSO: the pooling of the leave-one-set-out runs."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-08"))

import mfloso  # noqa: E402


def _w(p, hold, lists):
    p.write_text(json.dumps(dict(hold=hold, **lists)))
    return str(p)


def test_merge_joins_the_sets(tmp_path):
    a = _w(tmp_path / "a.json", [["np3", "m1", 0, "K1"]],
           dict(ens_p5={"np3|m1": ["A"]}, ens={"np3|m1": ["A"]}, report={"np3|m1": ["B"]}, base={"np3|m1": ["B"]}))
    b = _w(tmp_path / "b.json", [["nkf", "m2", 0, "K2"]],
           dict(ens_p5={"nkf|m2": ["C"]}, ens={"nkf|m2": ["C"]}, report={"nkf|m2": ["D"]}, base={"nkf|m2": ["D"]}))
    rows, L = mfloso.merge([a, b])
    assert rows == [("np3", "m1", 0, "K1"), ("nkf", "m2", 0, "K2")]
    assert L["ens_p5"] == {("np3", "m1"): ["A"], ("nkf", "m2"): ["C"]}
    assert L["report"][("nkf", "m2")] == ["D"]


def test_merge_refuses_a_molecule_twice(tmp_path):
    lists = dict(ens_p5={"np3|m1": ["A"]}, ens={"np3|m1": ["A"]}, report={"np3|m1": ["B"]}, base={"np3|m1": ["B"]})
    a = _w(tmp_path / "a.json", [["np3", "m1", 0, "K1"]], lists)
    b = _w(tmp_path / "b.json", [["np3", "m1", 0, "K1"]], lists)
    with pytest.raises(SystemExit):
        mfloso.merge([a, b])
