"""12-08 H-EV250: exp/2026-12-08/box_mf.py runs the pushed cell when given and tells a refusal from a re-rank."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "exp/2026-12-08")]

import box_mf  # noqa: E402


def test_cell_source_prefers_the_pushed_cell(tmp_path):
    f = tmp_path / "cell.py"
    f.write_text("# ---- CASMI own: H-MULTIFAM pushed\nprint(1)\n", encoding="utf-8")
    assert box_mf.cell_source(str(f)).startswith("# ---- CASMI own: H-MULTIFAM pushed")


def test_cell_source_builds_from_the_repo_without_a_file():
    assert box_mf.cell_source(None).startswith("# ---- CASMI own: H-MULTIFAM")


def test_ran_needs_the_status_written_after_the_replacement():
    assert box_mf.ran({"agree": 0.99, "lists_changed": 3, "families_ok": ["gbdt"]})
    assert not box_mf.ran({})
    assert not box_mf.ran(None)
    assert not box_mf.ran({"selftest": True, "agree": 0.99})
