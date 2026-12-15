"""11-25 H-STACK-SUB: tools/stackapply.py reorders the submission inside rank 1's formula block by the saved stacker (numpy only)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stackapply as A


def W_one_feature(sign=1.0):
    """a net whose score is sign * relu-ish(feature f) (one hidden unit, large weights make GELU ~ identity on positives)"""
    return dict(
        feats=["f"],
        mu=[0.0],
        sd=[1.0],
        mode="formula",
        nets=[dict(w1=[[1.0]], b1=[10.0], w2=[[sign]], b2=[0.0])],
    )


def frame(f, top1):
    return pd.DataFrame(
        dict(
            mol=["m"] * len(f),
            molecule_id=["m"] * len(f),
            rank=range(1, len(f) + 1),
            f=f,
            top1_formula=top1,
            cand=[f"c{i}" for i in range(len(f))],
        )
    )


def test_scores_equal_the_mlp():
    W = W_one_feature()
    s = A.net_scores(W, np.array([[0.0], [1.0]]))
    assert len(s) == 1 and np.allclose(s[0], [10.0, 11.0], atol=1e-6)


def test_formula_mode_reorders_only_rank1_block_slots():
    d = frame(
        [0.0, 5.0, 9.0, 3.0], [True, False, True, True]
    )  # block = positions 0, 2, 3; c1 keeps slot 1
    sub = pd.DataFrame(
        dict(molecule_id=["m", "x"], smiles=["c0;c1;c2;c3", "y0;y1"])
    )
    out = A.apply(sub, d, W_one_feature())
    assert out.smiles.tolist() == [
        "c2;c1;c3;c0",
        "y0;y1",
    ] and out.molecule_id.tolist() == ["m", "x"]


def test_a_list_longer_than_the_frame_keeps_its_tail_and_mismatch_is_left_alone():
    d = frame([0.0, 9.0], [True, True])
    sub = pd.DataFrame(dict(molecule_id=["m"], smiles=["c0;c1;t2"]))
    assert A.apply(sub, d, W_one_feature()).smiles.tolist() == ["c1;c0;t2"]
    bad = pd.DataFrame(
        dict(molecule_id=["m"], smiles=["zz;c1"])
    )  # the frame was built from another list: unchanged
    assert A.apply(bad, d, W_one_feature()).smiles.tolist() == ["zz;c1"]


def test_keep_leaves_listed_molecules_unchanged():
    """11-27 H-STACK-NOVEL: molecules in `keep` (rank 1 is a train structure) are not re-ordered; others are"""
    d = pd.concat(
        [
            frame([0.0, 9.0], [True, True]),
            frame([0.0, 9.0], [True, True]).assign(mol="n", molecule_id="n"),
        ],
        ignore_index=True,
    )
    sub = pd.DataFrame(dict(molecule_id=["m", "n"], smiles=["c0;c1", "c0;c1"]))
    out = A.apply(sub, d, W_one_feature(), keep={"m"})
    assert out.smiles.tolist() == ["c0;c1", "c1;c0"]
    assert A.apply(sub, d, W_one_feature()).smiles.tolist() == [
        "c1;c0",
        "c1;c0",
    ]
