"""tools/fp10k.py (11-16, H-FP10K): the public FPNet's fingerprint layout."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fp10k as P, fpmodel as F


def test_layout_and_blocks():
    r = P.raw_bits("CC(=O)Oc1ccccc1C(=O)O")
    assert (
        P.RAW == 16551
        and r.shape == (16551,)
        and r.dtype == np.uint8
        and set(np.unique(r)) <= {0, 1}
    )
    # the first block is the 4096-bit Morgan radius 2 fingerprint; folded to 2048 bits it is tools/fpmodel.py's
    e4 = r[:4096]
    folded = e4[:2048] | e4[2048:]
    own = np.unpackbits(F.morgan_packed("CC(=O)Oc1ccccc1C(=O)O"))
    assert (
        (folded == own).all()
        and r[-167:].sum() > 5
        and r[4096:8192].sum() >= e4.sum()
    )
    assert P.raw_bits("not a smiles") is None


def test_packed_selects_bits():
    bits = np.array([0, 5, 4096, 16550])
    r = P.raw_bits("CCO")
    p = P.packed("CCO", bits)
    assert (
        p.shape == (1,)
        and (np.unpackbits(p)[:4] == r[bits]).all()
        and P.packed("not a smiles", bits).tolist() == [0]
        and P.packed(None, bits).tolist() == [0]
    )
