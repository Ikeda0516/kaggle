"""CASMI 2026 metric, as the official scorer computes it (competition/code/metric/casmi-mean-reciprocal-rank.ipynb, read 11-16):
  a structure -> RemoveStereochemistry -> RDKit TautomerEnumerator().Canonicalize -> InChIKey[:14] (RDKit pinned at 2026.03.3);
  per molecule 1 / rank of the first guess whose key equals the answer's, 0 if none; the mean over the solution's molecules
  (a molecule missing from the submission scores 0). At most 25 guesses; a guess RDKit cannot parse is a miss.
  ik14(smiles)            the key (None if it cannot be parsed)
  mrr(solution, sub)      solution {molecule_id: answer smiles}, sub {molecule_id: [smiles, ...]}
  rr_from_keys / mrr_from_keys   the same on precomputed keys (CV: keys of the candidates computed once)
Tests: tests/test_metric.py (the official doctest cases)."""

from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
MAX_RANK = 25


@lru_cache(maxsize=1 << 20)
def ik14(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(_TAUT.Canonicalize(mol))[:14] or None
    except (ValueError, RuntimeError, TypeError):
        return None


def check_submission(sub, max_rank=MAX_RANK):
    for m, g in sub.items():
        g = [s.strip() for s in g if isinstance(s, str) and s.strip()]
        if not g:
            raise ValueError(f"No guesses for molecule_id {m}")
        if len(g) > max_rank:
            raise ValueError(
                f"At most {max_rank} semicolon-separated guesses per molecule_id, got {len(g)} for {m}"
            )


def rr_from_keys(sol_keys, sub_keys):
    out = {}
    for m, k in sol_keys.items():
        out[m] = 0.0
        for i, g in enumerate(sub_keys.get(m, [])[:MAX_RANK]):
            if g is not None and g == k:
                out[m] = 1.0 / (i + 1)
                break
    return out


def mrr_from_keys(sol_keys, sub_keys):
    rr = rr_from_keys(sol_keys, sub_keys)
    return sum(rr.values()) / len(rr) if rr else 0.0


def mrr(solution, sub):
    check_submission({m: g for m, g in sub.items()})
    sol_keys = {}
    for m, s in solution.items():
        k = ik14(s)
        if k is None:
            raise ValueError(
                f"Solution SMILES for molecule_id {m} could not be parsed: {s!r}"
            )
        sol_keys[m] = k
    return mrr_from_keys(
        sol_keys,
        {m: [ik14(s.strip()) for s in g if s.strip()] for m, g in sub.items()},
    )
