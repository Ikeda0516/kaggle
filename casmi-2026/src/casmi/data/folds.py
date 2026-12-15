"""Folds grouped by the metric's key, with leak checks.

A fold depends only on the key and the seed. Structures of
enveda-np-examples (the closest library to the test) never mix into the
ordinary folds: all their spectra, in every library, are excluded (-1)
or form their own fold (n).
"""

import hashlib

import polars as pl

NP_EXAMPLES = "enveda-np-examples"


class LeakError(ValueError):
    """One structure is on both sides of a split, or has no key."""


def fold_of(key, n=5, seed=0):
    """Return the fold of a key, the same in every process."""
    digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "big") % n


def assign(df, n=5, seed=0, np_examples="exclude", key="ik14c"):
    """Add the column fold."""
    if np_examples not in ("exclude", "own"):
        raise ValueError("np_examples is 'exclude' or 'own'")
    special = -1 if np_examples == "exclude" else n
    held = df.filter(pl.col("ingest_lib") == NP_EXAMPLES)[key]
    held = set(held.unique().to_list())
    uniq = df[key].unique().to_list()
    fold = {
        k: special if k in held else fold_of(k, n, seed)
        for k in uniq
        if k is not None
    }
    out = df.with_columns(
        pl.col(key)
        .replace_strict(fold, default=None, return_dtype=pl.Int64)
        .alias("fold")
    )
    leak_check(out, key)
    return out


def leak_check(df, key="ik14c", fold="fold"):
    """Raise LeakError unless every key lies in exactly one fold."""
    if df[fold].null_count() or df[key].null_count():
        raise LeakError("a row without a key or a fold")
    if df.filter(pl.col(key) == "").height:
        raise LeakError("an empty key")
    per = df.group_by(key).agg(pl.col(fold).n_unique().alias("n"))
    bad = per.filter(pl.col("n") > 1)
    if bad.height:
        first = bad[key].sort().head(3).to_list()
        raise LeakError(f"{bad.height} keys in two folds: {first}")


def split(df, k, key="ik14c"):
    """Return (train, valid) of fold k; excluded rows are in neither."""
    valid = df.filter(pl.col("fold") == k)
    if k < 0 or not valid.height:
        raise ValueError(f"no rows in fold {k}")
    train = df.filter((pl.col("fold") != k) & (pl.col("fold") >= 0))
    both = set(train[key]) & set(valid[key])
    if both:
        raise LeakError(f"{len(both)} keys on both sides")
    return train, valid
