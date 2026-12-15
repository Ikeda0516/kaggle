"""H-SAMEENV5 (PLAN.md 12-08): exp/2026-12-08/swapcount.py."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "swapcount", ROOT / "exp/2026-12-08/swapcount.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_rr():
    assert S.rr(["a", "b", "c"], "a") == 1.0
    assert S.rr(["a", "b", "c"], "c") == 1 / 3
    assert S.rr(["a", "b"], "z") == 0.0
    assert S.rr([], "z") == 0.0
    # only the top 25 count, as in the metric
    assert S.rr([f"k{i}" for i in range(30)], "k26") == 0.0


def test_count_kinds():
    ans = {"m1": "a", "m2": "a", "m3": "a", "m4": "a", "m5": "a"}
    before = {"m1": ["x", "a"],   # swap brings the answer up: new right
              "m2": ["a", "x"],   # swap pushes the answer down: old right
              "m3": ["x", "y"],   # swap among wrong ones: neither
              "m4": ["a", "x"],   # unchanged
              }                   # m5 has no list before
    after = {"m1": ["a", "x"],
             "m2": ["x", "a"],
             "m3": ["y", "x"],
             "m4": ["a", "x"],
             "m5": ["a"]}         # a list appears: counted as changed, new right
    r = S.count(before, after, ans)
    assert r["n"] == 5
    assert r["changed"] == 4
    assert (r["new_right"], r["old_right"], r["neither"]) == (2, 1, 1)
    # gains: m1 +0.5, m2 -0.5, m3 0, m4 0, m5 +1 -> +1.0 over 5
    assert abs(r["gain"] - 0.2) < 1e-9
    assert sorted(r["new_right_mols"]) == ["m1", "m5"]
    assert r["old_right_mols"] == ["m2"]


def test_count_missing_answer_lists():
    # molecules without an answer are not counted; a molecule only in the
    # lists is ignored
    r = S.count({"m1": ["a"], "zz": ["q"]}, {"m1": ["a"], "zz": ["r"]},
                {"m1": "a"})
    assert r["n"] == 1 and r["changed"] == 0 and r["gain"] == 0.0
