#!/usr/bin/env python3
"""The public FPNet's fingerprint (11-16, H-FP10K in PLAN.md), computed here with RDKit's standard generators:
  raw = ECFP4 (4096) + ECFP6 (4096) + FCFP4 (2048) + RDKit path, maxPath 6 (2048) + atom pair (2048) + topological torsion (2048) + MACCS (167)
  = 16,551 bits (the layout of the public casmi/chem.py, read as text); the public pool keeps the 10,226 bits whose frequency is in
  [0.005, 0.995] (work/pool/fp_bits.npy = their indices).
  raw_bits(smiles) -> uint8 [16551] or None;   packed(smiles, bits) -> the selected bits packed (uint8 [ceil(len(bits)/8)], zeros for a bad SMILES)
Check against the public pool: exp/2026-11-16/build_work_p10k.py --check. Tests: tests/test_fp10k.py."""

import numpy as np

BLOCKS = [
    ("ecfp4", 4096),
    ("ecfp6", 4096),
    ("fcfp4", 2048),
    ("rdk6", 2048),
    ("ap", 2048),
    ("tt", 2048),
    ("maccs", 167),
]
RAW = sum(n for _, n in BLOCKS)
_G = {}


def _gens():
    if not _G:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator as g

        RDLogger.DisableLog("rdApp.*")
        _G.update(
            ecfp4=g.GetMorganGenerator(radius=2, fpSize=4096),
            ecfp6=g.GetMorganGenerator(radius=3, fpSize=4096),
            fcfp4=g.GetMorganGenerator(
                radius=2,
                fpSize=2048,
                atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen(),
            ),
            rdk6=g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            ap=g.GetAtomPairGenerator(fpSize=2048),
            tt=g.GetTopologicalTorsionGenerator(fpSize=2048),
        )
    return _G


def raw_bits(smiles):
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys

    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        G = _gens()
        parts = [
            G[n].GetFingerprintAsNumPy(m).astype(np.uint8)
            for n, _ in BLOCKS
            if n != "maccs"
        ]
        parts.append(np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.uint8))
        return np.concatenate(parts)
    except Exception:
        return None


def packed(smiles, bits):
    r = raw_bits(smiles) if isinstance(smiles, str) else None
    return np.packbits(
        r[bits] if r is not None else np.zeros(len(bits), np.uint8)
    )
