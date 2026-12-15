"""DuckDB with explicit limits and its temporary files on ext4."""

import contextlib
import shutil
import tempfile
from pathlib import Path

import duckdb
import polars as pl

TMP = Path("/home/yuma/kg/casmi/work/duckdb_tmp")
BAD = ("/mnt/",)


@contextlib.contextmanager
def connect(memory="8GB", threads=4, tmp=TMP, max_tmp="20GB"):
    """Open an in-memory database; its temporary files go at the end."""
    tmp = Path(tmp)
    if str(tmp).startswith(BAD):
        raise ValueError(f"not a place for temporary files: {tmp}")
    tmp.mkdir(parents=True, exist_ok=True)
    inner = tempfile.mkdtemp(dir=tmp)
    con = duckdb.connect(
        config={
            "memory_limit": memory,
            "threads": threads,
            "temp_directory": inner,
            "max_temp_directory_size": max_tmp,
        }
    )
    try:
        yield con
    finally:
        con.close()
        shutil.rmtree(inner, ignore_errors=True)


def query(con, sql, params=None):
    """Run a query and return a Polars frame."""
    result = con.sql(sql, params=params or [])
    return pl.from_arrow(result.to_arrow_table())
