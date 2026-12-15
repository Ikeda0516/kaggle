"""The metric's key of a structure (ik14c), as Trust CV groups by it."""

import importlib.util
from pathlib import Path

import polars as pl

from casmi.data.io import WORK

CANON = WORK / "canon_ik14.parquet"
METRIC = Path(__file__).resolve().parents[3] / "tools/metric.py"


def load_canon(path=CANON):
    """Return the saved table normalized_smiles -> ik14c."""
    return pl.read_parquet(path)


def metric_key(smiles):
    """Return the official key of one SMILES (tools/metric.py)."""
    spec = importlib.util.spec_from_file_location("casmi_metric", METRIC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ik14(smiles)


def add_key(df, canon, missing="raise"):
    """Add the column ik14c; a structure without a key is an error.

    missing="compute" computes the keys that the table does not hold.
    """
    if canon["normalized_smiles"].n_unique() != canon.height:
        raise ValueError("the key table repeats a SMILES")
    if "ik14c" in df.columns:
        raise ValueError("ik14c exists already")
    table = canon.select("normalized_smiles", "ik14c")
    out = df.join(
        table, on="normalized_smiles", how="left", maintain_order="left"
    )
    lost = out.filter(pl.col("ik14c").is_null())["normalized_smiles"]
    lost = lost.unique().to_list()
    if not lost:
        return out
    found = {}
    if missing == "compute":
        found = {s: metric_key(s) for s in lost if s}
    bad = [s for s in lost if not found.get(s)]
    if bad:
        raise KeyError(f"{len(bad)} structures without a key: {bad[:3]}")
    new = pl.col("normalized_smiles").replace_strict(
        found, default=None, return_dtype=pl.String
    )
    return out.with_columns(pl.coalesce(pl.col("ik14c"), new).alias("ik14c"))
