"""Compact features of molecules and spectra."""

import hashlib

import numpy as np

N_ATOM = 64
N_BOND = 72
N_PEAK = 128
ADDUCTS = (
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)
ELEMENTS = (6, 7, 8, 16, 15, 9, 17, 35, 53, 14, 5, 34)
SIZES = (14, 7, 4, 3, 6, 3)
BONDS = {1.0: 1, 2.0: 2, 3.0: 3, 1.5: 4}


def mol_arrays(smiles):
    """Return (atoms [64, 6], bonds [72, 3]) or None."""
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    n, e = m.GetNumAtoms(), m.GetNumBonds()
    if not 0 < n <= N_ATOM or e > N_BOND:
        return None
    atoms = np.zeros((N_ATOM, 6), np.uint8)
    bonds = np.zeros((N_BOND, 3), np.uint8)
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        el = ELEMENTS.index(z) if z in ELEMENTS else 12
        q = a.GetFormalCharge()
        atoms[a.GetIdx()] = (
            el + 1,
            min(a.GetDegree(), 5) + 1,
            (q if abs(q) <= 1 else 0) + 2,
            int(a.GetIsAromatic()) + 1,
            min(a.GetTotalNumHs(), 4) + 1,
            int(a.IsInRing()) + 1,
        )
    for k, b in enumerate(m.GetBonds()):
        t = BONDS.get(float(b.GetBondTypeAsDouble()), 1)
        bonds[k] = (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), t)
    return atoms, bonds


def peaks(mz, intensity):
    """Return the strongest peaks as ([128] m/z, [128] intensity)."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(intensity, np.float64)
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    a, b = np.zeros(N_PEAK, np.float32), np.zeros(N_PEAK, np.float16)
    if len(mz):
        k = np.argsort(-it, kind="stable")[:N_PEAK]
        a[: len(k)] = mz[k]
        b[: len(k)] = np.maximum(it[k] / it[k[0]], 6e-5)
    return a, b


def adduct_id(text):
    """Return 1..10 for the test's adducts, 0 otherwise."""
    return ADDUCTS.index(text) + 1 if text in ADDUCTS else 0


def bucket(key, salt, n):
    """Return a stable bucket of a structure key."""
    d = hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") % n


def is_fresh(key):
    """Tell whether the structure never enters a CV training (20 %)."""
    return bucket(key, "lab-fresh", 5) == 0


def half(key):
    """Return 0 (tune) or 1 (hold) for a CV answer."""
    return bucket(key, "lab-half", 2)
