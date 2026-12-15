"""Re-rank a finished submission with frozen models (for the notebook).

Self-contained on purpose: only numpy, pandas, torch, RDKit and the
files chem.py and net.py of this package. Any problem leaves the list
of that molecule as it was.
"""

import json
from pathlib import Path

import numpy as np
import torch

from casmi.lab import chem, net

MISS = 40.0


def load_one(folder, device="cpu"):
    """Return (model, n_peak) of one frozen model."""
    folder = Path(folder)
    c = json.loads((folder / "config.json").read_text())["model"]
    m = net.Ranker(c)
    state = torch.load(
        folder / "model.pt", map_location="cpu", weights_only=True
    )
    m.load_state_dict({k: v.float() for k, v in state.items()})
    return m.to(device).eval(), c["n_peak"]


def load(folder, device="cpu"):
    """Return [(model, n_peak)] of the frozen models in a folder."""
    files = sorted(Path(folder).glob("*/model.pt"))
    if not files:
        raise FileNotFoundError(f"no models in {folder}")
    return [load_one(f.parent, device) for f in files]


@torch.no_grad()
def scores(models, spectra, smiles, device="cpu"):
    """Return one score per candidate (NaN = no graph)."""
    g = [chem.mol_arrays(s) for s in smiles]
    use = [i for i, x in enumerate(g) if x is not None]
    out = np.full(len(smiles), np.nan)
    if not use or not len(spectra):
        return out
    at = torch.as_tensor(np.stack([g[i][0] for i in use])).to(device)
    bo = torch.as_tensor(np.stack([g[i][1] for i in use])).to(device)
    total = np.zeros(len(use))
    for m, n_peak in models:
        part = np.zeros(len(use))
        for mz, it, prec, add in spectra:
            a, b = chem.peaks(mz, it)
            s = m(
                torch.as_tensor(a[:n_peak])[None].to(device),
                torch.as_tensor(b[:n_peak].astype(np.float32))[None].to(
                    device
                ),
                torch.tensor([prec], dtype=torch.float32, device=device),
                torch.tensor([chem.adduct_id(add)], device=device),
                at[None],
                bo[None],
            )
            part += s[0].float().cpu().numpy()
        total += standard(part)
    out[use] = total / len(models)
    return out


def standard(x):
    """Standardise; NaN stays out and becomes 0."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros(len(x))
    z = (x - x[ok].mean()) / (x[ok].std() + 1e-6)
    return np.where(ok, np.clip(z, -6, 6), 0.0)


def reorder(listed, scored, value, lam, drop):
    """Return the new order of a molecule's candidates.

    listed: the submission's list; scored: the scored candidates (the
    chain's order); value: {smiles: score}. drop=True leaves out the
    listed candidates that were never scored, and refills.
    """
    inside = set(scored)
    cand = [s for s in listed if not drop or s in inside]
    cand += [s for s in scored if s not in set(cand)]
    rank = {s: i + 1 for i, s in enumerate(listed)}
    base = np.array(
        [-np.log(rank.get(s, MISS + 0.01 * i)) for i, s in enumerate(cand)]
    )
    z = standard([value.get(s, np.nan) for s in cand])
    order = np.argsort(-(base + lam * z), kind="stable")
    return [cand[i] for i in order][:25]


def rerank(sub, ours, test, models, lam, drop, device="cpu"):
    """Return the re-ranked copy of a submission."""
    test = test.assign(molecule_id=test.molecule_id.astype(str))
    ours = ours.assign(molecule_id=ours.molecule_id.astype(str))
    spectra = dict(list(test.groupby("molecule_id")))
    by_mol = {
        m: t.sort_values("baseline_rank").smiles.tolist()
        for m, t in ours.groupby("molecule_id")
    }
    out, failed = [], 0
    for m, text in zip(sub.molecule_id.astype(str), sub.smiles, strict=True):
        listed = [s.strip() for s in str(text).split(";") if s.strip()]
        listed = list(dict.fromkeys(listed))
        scored = list(dict.fromkeys(by_mol.get(m, [])))
        try:
            q = spectra[m]
            cols = (
                q.ms2_mzs,
                q.ms2_normalized_intensities,
                q.precursor_mz,
                q.adduct,
            )
            pool = list(dict.fromkeys(listed + scored))
            v = scores(models, list(zip(*cols, strict=True)), pool, device)
            value = dict(zip(pool, v, strict=True))
            new = reorder(listed, scored, value, lam, drop and bool(scored))
        except Exception:  # noqa: BLE001
            new, failed = [], failed + 1
        out.append(";".join(new) if new else text)
    res = sub.copy()
    res["smiles"] = out
    res.attrs["failed"] = failed
    return res
