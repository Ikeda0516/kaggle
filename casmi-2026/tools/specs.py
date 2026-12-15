"""Spectrum preprocessing and similarity for CASMI (11-16).
  top_peaks(mz, it, precursor, k)  peaks above precursor + 2 Da and below 0.1% of the base peak dropped, the k most intense kept,
                                   sorted by m/z, sqrt intensities, L2-normalised -> (mz float32, it float32)
  cosine_many(q_mz, q_it, L_mz, L_it, tol)   approximate cosine of one query against many library spectra (padded [n, k] arrays):
                                   the sum of intensity products of peak pairs within tol Da (pairs, not a one-to-one matching)
Tests: tests/test_specs.py."""

import numpy as np


def top_peaks(mz, it, precursor, k=64, floor=0.001, above=2.0):
    mz = np.asarray(mz if mz is not None else [], np.float64)
    it = np.asarray(it if it is not None else [], np.float64)
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = (
        (it >= floor * it.max())
        & (mz <= precursor + above)
        & np.isfinite(mz)
        & (it > 0)
    )
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        s = np.argpartition(-it, k - 1)[:k]
        mz, it = mz[s], it[s]
    o = np.argsort(mz)
    mz, it = mz[o], np.sqrt(it[o])
    n = np.linalg.norm(it)
    return mz.astype(np.float32), (it / n if n > 0 else it).astype(np.float32)


def cosine_many(q_mz, q_it, L_mz, L_it, tol=0.01):
    """q: 1-D arrays (padding with it == 0 allowed); L: [n, k] padded. Returns [n] scores."""
    q = q_it > 0
    q_mz, q_it = q_mz[q], q_it[q]
    if len(q_mz) == 0 or L_mz.shape[0] == 0:
        return np.zeros(L_mz.shape[0], np.float32)
    n, k = L_mz.shape
    flat_mz = L_mz.ravel()
    flat_it = L_it.ravel()
    owner = np.repeat(np.arange(n), k)
    v = flat_it > 0
    flat_mz, flat_it, owner = flat_mz[v], flat_it[v], owner[v]
    o = np.argsort(flat_mz)
    flat_mz, flat_it, owner = flat_mz[o], flat_it[o], owner[o]
    lo = np.searchsorted(flat_mz, q_mz - tol, "left")
    hi = np.searchsorted(flat_mz, q_mz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return np.zeros(n, np.float32)
    qi = np.repeat(np.arange(len(q_mz)), cnt)
    li = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    out = np.zeros(n, np.float64)
    np.add.at(out, owner[li], q_it[qi] * flat_it[li])
    return np.minimum(out, 1.0).astype(np.float32)
