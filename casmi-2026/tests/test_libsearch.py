"""tools/libsearch.py: candidates by neutral mass, ranking by library spectra, the S1 / S2 masks, the fill to 25 (11-16)."""

import sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import libsearch as LS, specs as S


def spec(peaks, prec):
    return S.top_peaks([p for p, _ in peaks], [w for _, w in peaks], prec)


def toy():
    masses = [
        180.0634,
        180.0634 + 0.0005,
        180.0634 + 0.0008,
        250.1,
        179.9,
    ]  # 0-2 isomers / near-isobars, 3 far, 4 outside 10 ppm
    sp = [
        (0, 0, spec([(85.03, 1.0), (127.04, 0.6)], 181.07)),
        (1, 0, spec([(99.0, 1.0), (145.05, 0.5)], 181.07)),
        (
            2,
            1,
            spec([(85.03, 1.0), (127.04, 0.6)], 179.06),
        ),  # structure 2 has the query's peaks but only in negative mode
        (3, 0, spec([(85.03, 1.0)], 251.1)),
    ]
    MZ = np.zeros((len(sp), 64), np.float32)
    IT = np.zeros_like(MZ)
    for i, (_, _, (m, w)) in enumerate(sp):
        MZ[i, : len(m)] = m
        IT[i, : len(w)] = w
    return LS.Library(
        masses, [s for s, _, _ in sp], [md for _, md, _ in sp], MZ, IT
    )


def test_neutral_mass():
    assert LS.neutral_mass(181.070676, "[M+H]+") == pytest.approx(
        180.0634, abs=1e-5
    )
    assert LS.neutral_mass(179.056124, "[M-H]-") == pytest.approx(
        180.0634, abs=1e-5
    )
    assert LS.neutral_mass(383.1161, "[2M+Na]+") == pytest.approx(
        180.0634, abs=1e-3
    )
    assert np.isnan(LS.neutral_mass(100.0, "[M+X]+"))


def test_ranking_uses_same_mode_library_spectra_and_the_mask():
    lib = toy()
    q_mz, q_it = spec([(85.03, 1.0), (127.04, 0.6)], 181.07)
    q = [(q_mz, q_it, 181.070676, "[M+H]+", 0)]
    allm = np.ones(4, bool)
    r = LS.rank_molecule(lib, q, allm, top=3)
    assert r[0] == 0 and set(r[:3]) == {
        0,
        1,
        2,
    }  # 3 and 4 are outside 10 ppm / the fill comes after
    s1 = allm.copy()
    s1[0] = False  # the query's own structure has no library spectrum left
    r2 = LS.rank_molecule(lib, q, s1, top=3)
    assert (
        set(r2[:3]) == {0, 1, 2} and r2[0] == 0
    )  # all tie at score 0 -> the mass error decides (0 is exact)


def test_fill_and_allowed():
    lib = toy()
    q_mz, q_it = spec([(85.03, 1.0)], 181.07)
    r = LS.rank_molecule(
        lib, [(q_mz, q_it, 181.070676, "[M+H]+", 0)], np.ones(4, bool), top=25
    )
    assert (
        len(r) == 5 and len(set(r)) == 5
    )  # filled with every structure by mass distance
    allowed = np.array([False, True, True, True, True])
    r = LS.rank_molecule(
        lib,
        [(q_mz, q_it, 181.070676, "[M+H]+", 0)],
        np.ones(4, bool),
        top=25,
        allowed=allowed,
    )
    assert 0 not in r  # S3: the answer is not a candidate
