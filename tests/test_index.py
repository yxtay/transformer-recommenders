from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest

from xfmr_rec.index import LanceIndex, LanceIndexConfig, _id_filter

if TYPE_CHECKING:
    import pathlib

EMBEDDING_DIM = 32
NUM_ITEMS = 100


@pytest.fixture(scope="module")
def dataset() -> pa.Table:
    rng = np.random.default_rng(42)
    vectors = rng.random((NUM_ITEMS, EMBEDDING_DIM), dtype=np.float32)
    return pa.Table.from_pylist(
        [
            {"id": str(i), "text": f"item {i}", "embedding": vectors[i].tolist()}
            for i in range(NUM_ITEMS)
        ]
    )


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> LanceIndexConfig:
    return LanceIndexConfig(
        lancedb_path=str(tmp_path_factory.mktemp("lance_db")),
        table_name="items",
        embedding_col="embedding",
    )


@pytest.fixture(scope="module")
def index(config: LanceIndexConfig, dataset: pa.Table) -> LanceIndex:
    idx = LanceIndex(config)
    idx.index_data(dataset)
    return idx


def test_id_filter() -> None:
    assert _id_filter(["a", "b"]) == "id IN ('a', 'b')"
    assert "id NOT IN ('a')" in _id_filter(["a"], negate=True)
    # single quote is doubled, not left raw
    assert "'x''--'" in _id_filter(["x'--"])


def test_index_data(index: LanceIndex) -> None:
    assert index.table is not None
    assert index.table.count_rows() == NUM_ITEMS
    assert {"id", "text", "embedding"} <= set(index.table.schema.names)


def test_index_data_without_embedding(tmp_path: pathlib.Path) -> None:
    data = pa.table({"id": ["1", "2"], "text": ["a", "b"]})
    idx = LanceIndex(LanceIndexConfig(lancedb_path=str(tmp_path), table_name="t"))
    idx.index_data(data)
    assert idx.table is not None
    assert idx.table.count_rows() == 2


def test_index_data_overwrite(dataset: pa.Table, index: LanceIndex) -> None:
    table = index.table
    assert index.index_data(dataset) is table  # skipped
    try:
        assert index.index_data(dataset.slice(0, 80), overwrite=True).count_rows() == 80
    finally:
        index.index_data(dataset, overwrite=True)  # restore for other tests


def test_search_returns_nearest_first(index: LanceIndex, dataset: pa.Table) -> None:
    query = np.asarray(dataset["embedding"][7].as_py(), dtype=np.float32)
    result = index.search(query, limit=5)
    assert result.num_rows == 5
    assert result["id"][0].as_py() == "7"
    assert result["score"][0].as_py() == pytest.approx(1.0, abs=1e-3)
    scores = result["score"].to_pylist()
    assert scores == sorted(scores, reverse=True)


def test_search_exclude_ids(index: LanceIndex, dataset: pa.Table) -> None:
    query = np.asarray(dataset["embedding"][7].as_py(), dtype=np.float32)
    result = index.search(query, exclude_ids=["7", "8"], limit=10)
    ids = result["id"].to_pylist()
    assert len(ids) == 10
    assert not {"7", "8"} & set(ids)


def test_get_ids(index: LanceIndex) -> None:
    assert set(index.get_ids(["1", "2", "missing"])["id"].to_pylist()) == {"1", "2"}
    assert index.get_ids(["missing"]).num_rows == 0
    assert index.get_ids([]).num_rows == 0


def test_save_load(
    index: LanceIndex, config: LanceIndexConfig, tmp_path: pathlib.Path
) -> None:
    path = str(tmp_path / "saved")
    index.save(path)
    loaded = LanceIndex.load(config.model_copy(update={"lancedb_path": path}))
    assert loaded.table is not None
    assert loaded.table.count_rows() == NUM_ITEMS
