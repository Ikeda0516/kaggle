"""Metrics of a per-molecule table, as Trust CV v4 counts them.

A table has the columns cv (the CV set), set (the molecule group: A1,
B1, N2, ...) and one rr_<arm> column per arm. The v4 number and its SE
come from exp/2026-11-28/auto_report.py. The SE only covers the draw of
the molecules (docs/final_pick.md).
"""

import importlib.util
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
NP_EXAMPLES = "A1"


def _v4():
    path = REPO / "exp/2026-11-28/auto_report.py"
    spec = importlib.util.spec_from_file_location("casmi_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.v4


def bootstrap_se(x, seed=0, n=1000):
    """Return the molecule bootstrap SE of a mean."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), (n, len(x)))
    return float(x[draws].mean(axis=1).std())


def metrics(table, arm, ref=None):
    """Return the metrics of one arm (and of arm - ref)."""
    for col in (arm, ref):
        if col is not None and col not in table:
            raise KeyError(col)
    out = {"n_molecules": len(table)}
    for cv, t in table.groupby("cv"):
        out[f"mrr/{cv}"] = float(t[arm].mean())
        if ref is not None:
            d = (t[arm] - t[ref]).to_numpy()
            out[f"delta/{cv}"] = float(d.mean())
            out[f"se/{cv}"] = bootstrap_se(d)
            out[f"up/{cv}"] = int((d > 0).sum())
            out[f"down/{cv}"] = int((d < 0).sum())
    special = table[table["set"] == NP_EXAMPLES]
    if len(special):
        out["mrr_np_examples"] = float(special[arm].mean())
    if ref is not None:
        d = (table[arm] - table[ref]).to_numpy()
        group = table["set"].to_numpy()
        m, se, _ = _v4()(d, group, np.random.default_rng(0))
        out["v4_delta"], out["v4_se"] = float(m), float(se)
    return out


def load_arms(tag, oof):
    """Read the per-set tables that exp/2026-11-28/arms_p5.py wrote."""
    if not re.fullmatch(r"[A-Za-z0-9]+", tag):
        raise ValueError(f"odd tag {tag!r}")
    files = sorted(Path(oof).glob(f"armsp5_{tag}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no armsp5_{tag}_*.parquet in {oof}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_decomp(tag, oof):
    """Read the table that exp/2026-11-28/ct_decomp.py wrote."""
    return pd.read_parquet(Path(oof) / f"ctdec_{tag}.parquet")


def repo_dir():
    """Return the repository of this machine."""
    return Path(os.environ.get("CASMI_REPO", REPO))
