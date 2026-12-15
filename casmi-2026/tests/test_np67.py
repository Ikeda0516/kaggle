"""tools/np67.py (11-19 H-NP67): the generated natural-product-like SMILES as a mass-sorted tier in tools/pcrank.py's format."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import np67 as N, pcrank as P


def test_one_line_parses_and_drops_stereo():
    r = N.one_line("C[C@H](O)CC\n")
    assert (
        r is not None
        and "@" not in r[2]
        and abs(r[1] - 74.0732) < 1e-3
        and len(r[0]) == 14
    )
    assert (
        N.one_line("not_a_smiles") is None
        and N.one_line("") is None
        and N.one_line("C" * 500) is None
    )


def test_build_dedupes_and_sorts(tmp_path):
    src = tmp_path / "x.smi"
    src.write_text("CCO\nOCC\nC[C@H](O)CC\nCC(O)CC\nc1ccccc1\nbad(\nCCN\n")
    N.main(
        [
            "build",
            "--src",
            str(src),
            "--out",
            str(tmp_path / "np67_"),
            "--chunk",
            "3",
            "--nproc",
            "1",
        ]
    )
    T = P.Tier(str(tmp_path / "np67_"))
    assert (
        len(T) == 4
    )  # ethanol twice, 2-butanol twice (stereo dropped), benzene, ethylamine
    m = np.asarray(T.mass)
    assert (np.diff(m) >= 0).all()
    assert sorted(T.smiles(i) for i in range(len(T))) == sorted(
        ["CCO", "CCC(C)O", "c1ccccc1", "CCN"]
    )
