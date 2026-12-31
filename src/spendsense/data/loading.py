"""Memory-light access to the generated transactions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds

from spendsense.config import CATEGORIES, DATA_DIR

TRANSACTIONS = DATA_DIR / "raw" / "transactions.parquet"


def load_split(split: str, columns: list[str], path: Path = TRANSACTIONS) -> pa.Table:
    """Read only ``columns`` of one split. Stays in Arrow: ~5x smaller than object strings."""
    return ds.dataset(path).to_table(columns=columns, filter=ds.field("split") == split)


def labels(table: pa.Table) -> np.ndarray:
    """Encode the ``category`` column as int64 ids in ``CATEGORIES`` order."""
    col = table["category"]
    if pa.types.is_dictionary(col.type):
        col = col.cast(col.type.value_type)
    ids = col.combine_chunks().dictionary_encode()
    if isinstance(ids, pa.ChunkedArray):
        ids = ids.combine_chunks()
    lookup = np.array([CATEGORIES.index(c) for c in ids.dictionary.to_pylist()], dtype=np.int64)
    return lookup[ids.indices.to_numpy(zero_copy_only=False)]
