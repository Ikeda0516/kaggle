"""H-TAILCUT (PLAN.md 12-05): the pure parts of exp/2026-12-05/tailcut.py."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    sys.path[:0] = [str(ROOT / "exp/2026-12-03"), str(ROOT / "exp/2026-12-04"),
                    str(ROOT / "src"), str(ROOT / "tools")]
    spec = importlib.util.spec_from_file_location(
        "tailcut", ROOT / "exp/2026-12-05/tailcut.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_snapshots_are_read_by_index(tmp_path):
    T = load()
    for n in ("snap_c10.csv", "snap_c32.csv", "snap_c105.csv", "x.csv",
              "snap_cx.csv", "p5_snap_c12.csv"):
        (tmp_path / n).write_text("molecule_id,smiles\n")
    assert sorted(T.snapshots(tmp_path)) == [10, 32, 105]


def test_the_list_at_a_cut_is_the_last_snapshot_at_or_before_it():
    T = load()
    snaps = {12: "a", 31: "b", 36: "c"}
    assert T.at_or_before(snaps, 11) is None
    assert T.at_or_before(snaps, 12) == "a"
    assert T.at_or_before(snaps, 35) == "b"
    assert T.at_or_before(snaps, 99) == "c"


def test_the_choice_needs_the_step_and_takes_the_best():
    T = load()
    assert T.choose({31: 0.30, 32: 0.301}, 0.30, 0.002) is None
    assert T.choose({31: 0.303, 32: 0.305, 33: 0.302}, 0.30, 0.002) == 32
    assert T.choose({}, 0.30, 0.002) is None
    # a tie keeps the later cut (fewer stages removed)
    assert T.choose({31: 0.305, 34: 0.305}, 0.30, 0.002) == 34
