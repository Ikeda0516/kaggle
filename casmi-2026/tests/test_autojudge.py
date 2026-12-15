"""tools/autojudge.py (11-17): registry parsing, the adoption rule, the paired scores from oof files, readiness and placing."""

import os, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import autojudge as J


def test_registry_keeps_only_well_formed_lines():
    t = "# c\nok1\tref\twork\tB\nok2\tref\twork_p10k\tC\nbad\tref\t/etc\tB\n../x\tref\twork\tB\nshort\tref\twork\nz\tr\twork\tA\n"
    assert J.parse_registry(t) == [
        ("ok1", "ref", "work", "B"),
        ("ok2", "ref", "work_p10k", "C"),
    ]


def test_decide():
    assert (
        J.decide(0.001, 0.0, -1, "B")
        and not J.decide(0.001, -0.001, 1, "B")
        and J.decide(0.001, -1, 0.002, "C")
        and not J.decide(0.0, 1, 1, "C")
    )


def test_scores_from_oof(tmp_path):
    rng = np.random.default_rng(0)
    for t, add in (("t", 0.05), ("r", 0.0)):
        for n in "ABC":
            pd.DataFrame(
                {
                    "mol": [f"{n}{i}" for i in range(200)],
                    "rr_narrow": np.clip(rng.random(200) * 0.5 + add, 0, 1),
                }
            ).to_parquet(tmp_path / f"cv2_{t}_{n}_S2.parquet")
    s = J.scores("t", "r", "B", oof=str(tmp_path))
    assert (
        s["mu"] > 0
        and s["dB"] > 0
        and s["adopt"]
        and abs(s["d"] - 0.05) < 0.05
    )


def test_ready_and_place(tmp_path):
    d = tmp_path / "work/fp/x"
    d.mkdir(parents=True)
    for n in "AB":
        (d / f"pred_{n}.npz").write_bytes(b"1")
    assert not J.ready("x", tmp_path)
    (d / "pred_C.npz").write_bytes(b"1")
    os.symlink("/etc/passwd", d / "evil")
    assert J.ready("x", tmp_path)
    J.place("x", "work_p10k", tmp_path)
    assert sorted(p.name for p in (tmp_path / "work_p10k/fp/x").iterdir()) == [
        "pred_A.npz",
        "pred_B.npz",
        "pred_C.npz",
    ]
    J.place("x", "work", tmp_path)
    assert not (tmp_path / "work/fp/x/x").exists()
