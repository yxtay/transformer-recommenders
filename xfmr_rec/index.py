from __future__ import annotations

import datetime as dt
import math
import shutil
import warnings
from typing import TYPE_CHECKING

import lancedb
import lancedb.table
import pyarrow as pa
import pyarrow.compute as pc
import pydantic
from lancedb.index import FTS, BTree, IvfRq
from loguru import logger
from sqlalchemy import column, literal

from xfmr_rec.settings import settings

if TYPE_CHECKING:
    import numpy as np


def _id_filter(ids: list[str], *, negate: bool = False) -> str:
    """Build a quoted SQL ``id [NOT] IN (...)`` filter."""
    values = [literal(id_) for id_ in ids]
    expr = column("id").not_in(values) if negate else column("id").in_(values)
    return str(expr.compile(compile_kwargs={"literal_binds": True}))


class LanceIndexConfig(pydantic.BaseModel):
    """Configuration for a LanceDB index.

    The table must have ``id`` and ``text`` columns.

    Attributes:
        lancedb_path (str): Path to the LanceDB store.
        table_name (str): Name of the table within the LanceDB store.
        embedding_col (str | None): Name of the precomputed embedding column;
            no vector index is built when ``None``.
    """

    lancedb_path: str = settings.lance_db_path
    table_name: str = settings.items_table_name
    embedding_col: str | None = None


class LanceIndex:
    """Index implementation using LanceDB for fast vector and text search."""

    def __init__(self, config: LanceIndexConfig) -> None:
        """Initialize index with config; call open_table() or index_data() to activate."""
        super().__init__()
        self.config = config
        self.table: lancedb.table.Table | None = None

    def save(self, path: str) -> None:
        """Copy the LanceDB directory to the given path."""
        shutil.copytree(self.config.lancedb_path, path)

    @classmethod
    def load(cls, config: LanceIndexConfig) -> LanceIndex:
        """Create an index and open the existing table."""
        index = cls(config)
        index.open_table()
        return index

    def open_table(self) -> lancedb.table.Table:
        """Connect to LanceDB and open the configured table."""
        db = lancedb.connect(self.config.lancedb_path)
        self.table = db.open_table(self.config.table_name)
        self._log_table()
        return self.table

    def index_data(
        self, data: pa.Table, *, overwrite: bool = False
    ) -> lancedb.table.Table:
        """Create a table with scalar, FTS and (if configured) vector indices.

        Args:
            data (pa.Table): Rows to index; requires ``id`` and ``text`` columns.
            overwrite (bool): If ``True`` replace an existing table.

        Returns:
            lancedb.table.Table: The created or existing LanceDB table.
        """
        if self.table is not None and not overwrite:
            return self.table

        # scalar index does not work on large_string
        schema = data.schema.set(
            data.schema.get_field_index("id"), pa.field("id", pa.string())
        )

        embedding_col = self.config.embedding_col
        if embedding_col:
            embedding_dim = len(data[embedding_col][0])
            schema = schema.set(
                # embedding column must be fixed size float array
                schema.get_field_index(embedding_col),
                pa.field(embedding_col, pa.list_(pa.float32(), embedding_dim)),
            )

        db = lancedb.connect(self.config.lancedb_path)
        self.table = db.create_table(
            self.config.table_name,
            data=data.to_batches(max_chunksize=1024),
            schema=schema,
            mode="overwrite",
        )
        self.table.create_index("id", config=BTree())
        self.table.create_index("text", config=FTS())

        if embedding_col:
            # rule of thumb: nlist ~= 4 * sqrt(n_vectors)
            num_partitions = 2 ** int(math.log2(max(1, data.num_rows)) / 2)
            self.table.create_index(
                embedding_col,
                config=IvfRq(distance_type="cosine", num_partitions=num_partitions),
            )

        # the table was just rebuilt and nothing else uses it yet, so dropping all
        # old versions is safe and keeps the saved index small
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"optimize\(cleanup_older_than=0\)"
            )
            self.table.optimize(
                cleanup_older_than=dt.timedelta(days=0), delete_unverified=True
            )

        self._log_table()
        return self.table

    def search(
        self,
        embedding: np.typing.NDArray[np.float32],
        exclude_ids: list[str] | None = None,
        limit: int = settings.top_k,
    ) -> pa.Table:
        """Vector search for the nearest rows, excluding ``exclude_ids``.

        Returns:
            pa.Table: Matching rows with a cosine-like ``score`` column
            (``1 - _distance``).
        """
        assert self.table is not None

        query = self.table.search(embedding).nprobes(8).refine_factor(4).limit(limit)
        if exclude_ids:
            query = query.where(_id_filter(exclude_ids, negate=True), prefilter=True)

        result = query.to_arrow()
        return result.append_column("score", pc.subtract(1, result["_distance"]))

    def get_ids(self, ids: list[str]) -> pa.Table:
        """Look up rows by ID list using the scalar index."""
        assert self.table is not None

        if not ids:
            return self.table.head(0)

        return self.table.search().where(_id_filter(ids)).to_arrow()

    def _log_table(self) -> None:
        assert self.table is not None
        logger.info(f"{self.__class__.__name__}: {self.table}")
        logger.info(
            f"num_items: {self.table.count_rows()}, columns: {self.table.schema.names}"
        )
