"""tools/mspred_decoys.py (11-20 H-ICEFT): same-formula decoys from the PubChem tier for GLACIER's contrastive fine-tuning."""

import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mspred_decoys as Dc
from test_pcrank import fake_tier


def test_isomers_of_a_formula(tmp_path):
    fake_tier(tmp_path, ["CCO", "COC", "CCCO", "CC(C)O", "COCC", "c1ccccc1"])
    import pcrank as P

    T = P.Tier(str(tmp_path))
    out = Dc.isomers(T, "C3H8O", cap=10)
    assert (
        sorted(s for s, _ in out) == sorted(["CCCO", "CC(C)O", "CCOC"])
    )  # canonical SMILES (methyl ethyl ether) and all(len(k) == 27 for _, k in out)
    assert (
        Dc.isomers(T, "C2H6O", cap=1).__len__() == 1
        and Dc.isomers(T, "C9H9", cap=5) == []
    )
    assert Dc.exact_mass("C2H6O") - 46.0419 < 1e-3
