import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp" / "2026-12-14"), str(ROOT / "tools")]
import guard  # noqa: E402
import mknb  # noqa: E402

CELLS = [mknb.post_cell("pcfwd_ext", {}), mknb.post_cell("extd", {}), mknb.post_cell("pubex", {})]


def test_both_cells_are_guarded_once():
    new = guard.patch(CELLS)
    assert "<= 8.5," in new[0] and "<= 8.85," in new[1] and new[2] == CELLS[2]
    for s in new:
        compile(s, "cell", "exec")
    with pytest.raises(AssertionError):
        guard.patch(new)


@pytest.mark.parametrize("i", [0, 1])
def test_a_late_session_skips_and_an_early_one_goes_on(i, capsys):
    s = guard.patch(CELLS)[i]
    exec(s, {"NB_T0": time.time() - 8.9 * 3600})
    assert "skipped, submission.csv left as it was" in (o := capsys.readouterr().out) and "session is at 8.90 h" in o
    for g in ({"NB_T0": time.time() - 3600}, {}):
        exec(s, g)
        assert "session is at" not in (o := capsys.readouterr().out) and "skipped" in o  # no inputs here: it stops later, for that reason
