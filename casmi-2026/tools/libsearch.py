"""Library search for CASMI (11-16, the CV baseline; Trust CV v0 in PLAN.md).
For one molecule (one or more query spectra):
  1. each spectrum's neutral mass from its precursor m/z and adduct (ADDUCTS); candidates = structures of the structure table within
     max(ppm, abs_da) of it (the union over the molecule's spectra);
  2. a candidate's score from one query spectrum = the highest approximate cosine (tools/specs.cosine_many) against the candidate's
     library spectra of the same ionization mode that the library mask keeps; the molecule's score = the sum over its spectra;
  3. ranked by score, ties by the mass error; then filled to 25 with the structures nearest in mass (the structure DB, no spectra needed).
Structures, spectra and the mask are plain arrays, so the same code runs on the CV queries and on the test.
Tests: tests/test_libsearch.py."""

import numpy as np

PROTON = 1.007276
ADDUCTS = {  # adduct -> (shift added to M, multiplier of M); m/z = (mult * M + shift) for charge 1
    "[M+H]+": (PROTON, 1),
    "[M+NH4]+": (18.033823, 1),
    "[M-H2O+H]+": (PROTON - 18.010565, 1),
    "[M-2H2O+H]+": (PROTON - 36.021129, 1),
    "[M+Na]+": (22.989218, 1),
    "[M+K]+": (38.963158, 1),
    "[M-H]-": (-PROTON, 1),
    "[M-H2O-H]-": (-PROTON - 18.010565, 1),
    "[M+CH2O2-H]-": (46.005479 - PROTON, 1),
    "[M+Cl]-": (34.969402, 1),
    "[M]+": (-0.000549, 1),
    "[2M+H]+": (PROTON, 2),
    "[2M+Na]+": (22.989218, 2),
    "[2M-H]-": (-PROTON, 2),
}


def neutral_mass(prec, adduct):
    if adduct not in ADDUCTS:
        return np.nan
    s, k = ADDUCTS[adduct]
    return (prec - s) / k


class Library:
    """masses: [S] structure masses; spec_struct: [N] structure index of each library spectrum; spec_mode: [N] 0/1 (pos/neg);
    MZ, IT: [N, k] padded peaks (tools/specs.top_peaks rows)"""

    def __init__(self, masses, spec_struct, spec_mode, MZ, IT):
        self.masses = np.asarray(masses, np.float64)
        self.order = np.argsort(self.masses)
        self.sorted = self.masses[self.order]
        self.MZ, self.IT, self.mode = MZ, IT, np.asarray(spec_mode)
        o = np.argsort(spec_struct, kind="stable")
        self.by_struct = o
        self.start = np.searchsorted(
            np.asarray(spec_struct)[o], np.arange(len(masses) + 1)
        )

    def spectra_of(self, s, mode, mask):
        r = self.by_struct[self.start[s] : self.start[s + 1]]
        return r[(self.mode[r] == mode) & mask[r]]

    def near(self, M, ppm=10.0, abs_da=0.003):
        tol = max(M * ppm * 1e-6, abs_da)
        a, b = np.searchsorted(self.sorted, [M - tol, M + tol])
        return self.order[a:b]

    def nearest(self, M, n):
        i = np.searchsorted(self.sorted, M)
        lo, hi = max(0, i - n), min(len(self.sorted), i + n)
        c = self.order[lo:hi]
        return c[np.argsort(np.abs(self.masses[c] - M), kind="stable")][:n]


def rank_molecule(lib, spectra, mask, ppm=10.0, top=25, allowed=None):
    """spectra: list of (q_mz, q_it, precursor, adduct, mode). allowed: optional boolean [S] (structures allowed as candidates).
    Returns structure indices, best first (at most top)."""
    from specs import cosine_many

    Ms = [neutral_mass(p, a) for _, _, p, a, _ in spectra]
    Ms = [m for m in Ms if np.isfinite(m)]
    if not Ms:
        return np.zeros(0, int)
    cand = np.unique(np.concatenate([lib.near(m, ppm) for m in Ms]))
    if allowed is not None:
        cand = cand[allowed[cand]]
    score = np.zeros(len(cand))
    M0 = float(np.median(Ms))
    for q_mz, q_it, p, a, mode in spectra:
        rows = [lib.spectra_of(s, mode, mask) for s in cand]
        flat = np.concatenate(rows) if rows else np.zeros(0, int)
        if len(flat) == 0:
            continue
        sims = cosine_many(q_mz, q_it, lib.MZ[flat], lib.IT[flat])
        owner = np.repeat(np.arange(len(cand)), [len(r) for r in rows])
        best = np.zeros(len(cand))
        np.maximum.at(best, owner, sims)
        score += best
    err = np.abs(lib.masses[cand] - M0)
    ranked = list(cand[np.lexsort((err, -score))][:top])
    if len(ranked) < top:
        seen = set(ranked)
        for s in lib.nearest(M0, 4 * top):
            if s not in seen and (allowed is None or allowed[s]):
                ranked.append(s)
                seen.add(s)
            if len(ranked) >= top:
                break
    return np.asarray(ranked[:top], int)
