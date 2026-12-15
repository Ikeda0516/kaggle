"""tools/pcrank.py (11-18 H-C2PC): our first stage over PubChem-scale candidates (the public PubChem tier: pc_mass, pc_off, pc_smiles)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pcrank as P, fpmodel as F, metric as M
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt


def fake_tier(tmp, smiles):
    ms = sorted((ExactMolWt(Chem.MolFromSmiles(s)), s) for s in smiles)
    b = [s.encode() for _, s in ms]
    off = np.concatenate([[0], np.cumsum([len(x) for x in b])]).astype(
        np.int64
    )
    np.save(tmp / "pc_mass.npy", np.array([m for m, _ in ms]))
    np.save(tmp / "pc_off.npy", off)
    np.save(tmp / "pc_smiles.npy", np.frombuffer(b"".join(b), np.uint8))
    return ms


def test_tier_window_and_smiles(tmp_path):
    ms = fake_tier(tmp_path, ["CCO", "COC", "CCCO", "CC(C)O", "c1ccccc1"])
    T = P.Tier(str(tmp_path))
    assert len(T) == 5 and T.smiles(0) == ms[0][1]
    lo, hi = T.window(ExactMolWt(Chem.MolFromSmiles("CCCO")), b=0.0, W=5.0)
    assert sorted(T.smiles(i) for i in range(lo, hi)) == [
        "CC(C)O",
        "CCCO",
    ]  # propanols only, the isomers
    assert T.window(1000.0, 0.0, 5.0)[0] == T.window(1000.0, 0.0, 5.0)[1]


def test_rank_one_molecule_puts_the_best_fingerprint_first():
    cands = ["CCCO", "CC(C)O", "CC(C)(C)O"]
    target = F.morgan_packed("CC(C)O")
    bits = np.unpackbits(target).astype(np.float32)
    prob = np.clip(
        bits * 0.98 + 0.01, 0.01, 0.99
    )  # a model that predicts isopropanol's bits
    r = P.rank_one(
        cands, prob, None, F.morgan_packed, M.ik14("CC(C)O"), keep=2
    )
    assert (
        r["n"] == 3
        and r["present"]
        and r["rank"] == 1
        and r["smiles"][0] == "CC(C)O"
        and len(r["smiles"]) == 2
        and r["isans"].tolist() == [True, False]
    )
    r = P.rank_one(
        cands, prob, None, F.morgan_packed, M.ik14("CCCCCC"), keep=2
    )
    assert not r["present"] and r["rank"] == 0 and not r["isans"].any()
    assert P.rank_one([], prob, None, F.morgan_packed, "X", keep=2)["n"] == 0
