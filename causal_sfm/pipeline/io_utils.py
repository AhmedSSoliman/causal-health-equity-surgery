"""Cached loaders for large /orange parquet sources.

Reading the 60-batch IDEALIST parquets or the 41.9 GB MIMIC chartevents
directly off the Lustre filesystem is 10-50x slower than local NVMe and can
take 2+ hours. These helpers concat once, then pickle the result to CACHE_DIR
so subsequent runs load in seconds.

Pickle (not parquet) is used for the cache because the source frames contain
mixed-type object columns (e.g. ``zip``) that pyarrow refuses to serialize
under a single inferred schema.
"""
import glob
import os

import pandas as pd

from . import config


def _cache_path(name: str) -> str:
    return os.path.join(config.CACHE_DIR, f"causal_sfm_{name}.pkl")


def load_concat_parquet(pattern: str, name: str, columns=None, use_cache: bool = True,
                        filters=None) -> pd.DataFrame:
    """Load and concatenate all parquet files matching ``pattern``, with caching.

    Args:
        pattern: glob pattern for the batch files.
        name: cache key (used to build the pickle filename).
        columns: optional subset of columns to read.
        use_cache: if False, always re-read from source and refresh the cache.
        filters: optional pyarrow row filters; use a distinct ``name`` when filtering.

    Returns:
        Concatenated DataFrame.
    """
    cache = _cache_path(name)
    if use_cache and os.path.exists(cache):
        print(f"  [{name}] loading from cache {cache}")
        return pd.read_pickle(cache)

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match pattern: {pattern}")

    print(f"  [{name}] reading {len(files)} parquet files from source (caching)...")
    df = pd.concat(
        [pd.read_parquet(f, dtype_backend="numpy_nullable", columns=columns, filters=filters) for f in files],
        ignore_index=True,
    )
    df.to_pickle(cache)
    print(f"  [{name}] cached -> {cache}  shape={df.shape}")
    return df


def load_concat_csv(pattern: str, name: str, dtype=None, use_cache: bool = True,
                    columns=None) -> pd.DataFrame:
    """Load and concatenate all CSV files matching ``pattern``, with caching.

    ``columns`` restricts the read (usecols) so only needed columns are held;
    pass a distinct ``name`` when caching a pruned frame.
    """
    cache = _cache_path(name)
    if use_cache and os.path.exists(cache):
        print(f"  [{name}] loading from cache {cache}")
        return pd.read_pickle(cache)

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match pattern: {pattern}")

    print(f"  [{name}] reading {len(files)} CSV files from source (caching)...")
    df = pd.concat([pd.read_csv(f, dtype=dtype, usecols=columns) for f in files],
                   ignore_index=True)
    df.to_pickle(cache)
    print(f"  [{name}] cached -> {cache}  shape={df.shape}")
    return df


def strip_str_cols(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Cast the given columns to stripped strings in place (for stable joins)."""
    for c in cols:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    return df
