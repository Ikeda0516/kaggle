"""Read the competition parquet files by column and by row group."""

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

DATA = Path("/home/yuma/kg/casmi/data")
WORK = Path("/home/yuma/kg/casmi/work")
TRAIN = DATA / "train.parquet"
TEST = DATA / "test.parquet"


def scan(path=TRAIN, columns=None):
    """Return a lazy frame limited to the given columns."""
    if columns is None:
        return pl.scan_parquet(path)
    have = pq.read_schema(path).names
    for name in columns:
        if name not in have:
            raise KeyError(name)
    return pl.scan_parquet(path).select(columns)


def n_row_groups(path=TRAIN):
    """Return the number of row groups."""
    return pq.ParquetFile(path).num_row_groups


def row_group(path, index, columns=None):
    """Return one row group as a data frame (pyarrow's order)."""
    table = pq.ParquetFile(path).read_row_group(index, columns)
    return pl.from_arrow(table)
