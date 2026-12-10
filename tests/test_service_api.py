"""Unit tests for the BentoML service classes, calling the undecorated methods with stubs."""

from __future__ import annotations

import asyncio
import types
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import numpy as np
import pyarrow as pa
import pytest
from bentoml.exceptions import BadInput, NotFound

from tests.conftest import EMBEDDING_DIM
from xfmr_rec.index import LanceIndex, LanceIndexConfig
from xfmr_rec.models import init_sent_transformer
from xfmr_rec.service import (
    Activity,
    ItemCandidate,
    ItemIndex,
    ItemQuery,
    Model,
    Query,
    Service,
    UserIndex,
    UserQuery,
)
from xfmr_rec.settings import settings

if TYPE_CHECKING:
    import pathlib

    from xfmr_rec.models import ModelConfig


def fn(cls: Any, name: str) -> Any:
    """Return the plain function behind a ``@bentoml.service`` method."""
    attr = vars(cls.inner)[name]
    return getattr(attr, "func", attr)


def bind(cls: Any, stub: types.SimpleNamespace) -> types.SimpleNamespace:
    """Attach the real (undecorated) methods of ``cls`` to ``stub`` unless overridden."""
    for name, attr in vars(cls.inner).items():
        func = getattr(attr, "func", attr)
        if callable(func) and not name.startswith("__") and not hasattr(stub, name):
            setattr(stub, name, types.MethodType(func, stub))
    return stub


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def item(item_id: str, value: float = 0.0) -> ItemQuery:
    return ItemQuery(
        item_id=item_id,
        item_text=f"text {item_id}",
        embedding=np.full(EMBEDDING_DIM, value, dtype=np.float32),
    )


# ── ItemIndex / UserIndex (real LanceDB in a tmp dir) ─────────────────────


def stub_index(cls: Any, root: pathlib.Path, table_name: str) -> Any:
    obj = object.__new__(cls.inner)
    obj.model_ref = types.SimpleNamespace(path_of=lambda path: str(root / path))
    cls.inner.__init__(obj)
    assert obj.index.config.table_name == table_name
    return obj


@pytest.fixture
def item_index(tmp_path: pathlib.Path) -> Any:
    rng = np.random.default_rng(0)
    data = pa.Table.from_pylist(
        [
            {
                "id": str(i),
                "text": f"text {i}",
                "embedding": rng.random(EMBEDDING_DIM, dtype=np.float32).tolist(),
            }
            for i in range(1, 31)
        ]
    )
    LanceIndex(
        LanceIndexConfig(
            lancedb_path=str(tmp_path / settings.lance_db_path),
            table_name=settings.items_table_name,
            embedding_col="embedding",
        )
    ).index_data(data)
    return stub_index(ItemIndex, tmp_path, settings.items_table_name)


@pytest.fixture
def user_index(tmp_path: pathlib.Path) -> Any:
    activity = {"item_id": ["1", "2"], "item_text": ["a", "b"], "event_value": [4, 2]}
    data = pa.Table.from_pylist(
        [
            {"id": "7", "text": "user 7", "history": activity, "target": activity},
            {"id": "8", "text": "user 8", "history": activity, "target": activity},
        ]
    )
    LanceIndex(
        LanceIndexConfig(
            lancedb_path=str(tmp_path / settings.lance_db_path),
            table_name=settings.users_table_name,
        )
    ).index_data(data)
    return stub_index(UserIndex, tmp_path, settings.users_table_name)


def test_item_index_get_id(item_index: Any) -> None:
    result = fn(ItemIndex, "get_id")(item_index, "3")
    assert isinstance(result, ItemQuery)
    assert (result.item_id, result.item_text) == ("3", "text 3")
    assert result.embedding is not None
    assert result.embedding.shape == (EMBEDDING_DIM,)


def test_item_index_get_id_not_found(item_index: Any) -> None:
    with pytest.raises(NotFound, match="item not found"):
        fn(ItemIndex, "get_id")(item_index, "missing")


def test_item_index_get_ids(item_index: Any) -> None:
    result = fn(ItemIndex, "get_ids")(item_index, ["1", "2", "missing"])
    assert set(result) == {"1", "2"}
    assert result["2"].item_text == "text 2"


def test_item_index_search(item_index: Any) -> None:
    embedding = fn(ItemIndex, "get_id")(item_index, "5").embedding
    result = fn(ItemIndex, "search")(
        item_index, Query(embedding=embedding, exclude_ids=["5"], limit=3)
    )
    assert len(result) == 3
    assert all(isinstance(c, ItemCandidate) for c in result)
    assert "5" not in {c.item_id for c in result}
    assert [c.score for c in result] == sorted((c.score for c in result), reverse=True)


def test_user_index_get_id(user_index: Any) -> None:
    result = fn(UserIndex, "get_id")(user_index, "7")
    assert isinstance(result, UserQuery)
    assert result.user_id == "7"
    assert result.history == Activity(
        item_id=["1", "2"], item_text=["a", "b"], event_value=[4, 2]
    )


def test_user_index_get_id_not_found(user_index: Any) -> None:
    with pytest.raises(NotFound, match="user not found"):
        fn(UserIndex, "get_id")(user_index, "missing")


# ── Model.embed (real tiny sentence transformer) ──────────────────────────


@pytest.fixture(scope="module")
def model_stub(model_config: ModelConfig) -> types.SimpleNamespace:
    st = init_sent_transformer(model_config).eval()
    stub = types.SimpleNamespace(
        model=st,
        embed_dim=st.get_embedding_dimension(),
        max_seq_length=lambda: st.max_seq_length,
    )
    return bind(Model, stub)


def test_model_embed(model_stub: types.SimpleNamespace) -> None:
    rng = np.random.default_rng(0)
    queries = [
        Query(input_embeds=rng.random((3, EMBEDDING_DIM), dtype=np.float32)),
        Query(input_embeds=rng.random((1, EMBEDDING_DIM), dtype=np.float32)),
        Query(),  # no history -> still embedded from a zero row
    ]
    out = fn(Model, "embed")(model_stub, queries)
    assert out is queries
    assert all(
        q.embedding is not None and q.embedding.shape == (EMBEDDING_DIM,) for q in out
    )


def test_model_embed_ignores_batch_padding(model_stub: types.SimpleNamespace) -> None:
    rng = np.random.default_rng(1)
    short = rng.random((1, EMBEDDING_DIM), dtype=np.float32)
    alone = Query(input_embeds=short)
    batched = Query(input_embeds=short.copy())
    longer = Query(input_embeds=rng.random((4, EMBEDDING_DIM), dtype=np.float32))
    embed = fn(Model, "embed")
    embed(model_stub, [alone])
    embed(model_stub, [batched, longer])
    np.testing.assert_allclose(alone.embedding, batched.embedding, atol=1e-5)


# ── Service orchestration (stubbed dependencies) ──────────────────────────


def make_service(**deps: Any) -> types.SimpleNamespace:
    stub = types.SimpleNamespace(**deps)
    return bind(Service, stub)


def async_ns(**methods: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(to_async=types.SimpleNamespace(**methods))


def test_process_query_builds_input_embeds() -> None:
    items = {"1": item("1", 1.0), "2": item("2", 2.0), "3": item("3", 3.0)}
    service = make_service(
        item_index=async_ns(get_ids=AsyncMock(return_value=items)),
        model=async_ns(max_seq_length=AsyncMock(return_value=2)),
    )
    query = run(service.process_query(Query(item_ids=["1", "x", "2", "3"])))
    assert query.item_ids == ["2", "3"]
    assert query.input_embeds is not None
    assert query.input_embeds[:, 0].tolist() == [2.0, 3.0]
    assert query.item_type_idx == [settings.default_type_id] * 2


def test_process_query_aligns_type_idx() -> None:
    items = {"1": item("1", 1.0), "2": item("2", 2.0), "3": item("3", 3.0)}
    service = make_service(
        item_index=async_ns(get_ids=AsyncMock(return_value=items)),
        model=async_ns(max_seq_length=AsyncMock(return_value=2)),
    )
    query = run(
        service.process_query(
            Query(item_ids=["1", "x", "2", "3"], item_type_idx=[1, 2, 3, 4])
        )
    )
    assert query.item_ids == ["2", "3"]
    assert query.item_type_idx == [3, 4]

    with pytest.raises(BadInput, match="aligned"):
        run(service.process_query(Query(item_ids=["1", "2"], item_type_idx=[1])))


def test_query_rejects_out_of_range_type_idx() -> None:
    with pytest.raises(ValueError, match="less than or equal"):
        Query(item_ids=["1"], item_type_idx=[6])


def test_process_query_noop_cases() -> None:
    service = make_service(
        item_index=async_ns(get_ids=AsyncMock()),
        model=async_ns(max_seq_length=AsyncMock(return_value=2)),
    )
    no_ids = Query()
    assert run(service.process_query(no_ids)) is no_ids
    embedded = Query(item_ids=["1"], input_embeds=np.zeros((1, 2), dtype=np.float32))
    assert run(service.process_query(embedded)) is embedded
    service.item_index.to_async.get_ids.assert_not_called()


def test_process_query_unknown_items_leave_no_embeds() -> None:
    service = make_service(
        item_index=async_ns(get_ids=AsyncMock(return_value={})),
        model=async_ns(max_seq_length=AsyncMock(return_value=2)),
    )
    query = run(service.process_query(Query(item_ids=["x"])))
    assert query.item_ids == []
    assert query.input_embeds is None


def test_embed_query_skips_when_nothing_to_do() -> None:
    embed = AsyncMock()
    service = make_service(model=async_ns(embed=embed))
    no_input = Query()
    done = Query(
        input_embeds=np.zeros((1, 2), dtype=np.float32),
        embedding=np.zeros(2, dtype=np.float32),
    )
    assert run(service.embed_query(no_input)) is no_input
    assert run(service.embed_query(done)) is done
    embed.assert_not_called()


def test_embed_query_delegates_to_model() -> None:
    query = Query(input_embeds=np.zeros((1, 2), dtype=np.float32))
    embedded = Query(embedding=np.ones(2, dtype=np.float32))
    embed = AsyncMock(return_value=[embedded])
    service = make_service(model=async_ns(embed=embed))
    assert run(service.embed_query(query)) is embedded
    embed.assert_awaited_once_with([query])


def test_recommend_with_query_excludes_input_items() -> None:
    candidates = [ItemCandidate(item_id="9", item_text="t", score=0.5)]
    search = AsyncMock(return_value=candidates)
    service = make_service(item_index=async_ns(search=search))
    service.process_query = AsyncMock(side_effect=lambda q: q)
    service.embed_query = AsyncMock(
        side_effect=lambda q: q.model_copy(update={"embedding": np.ones(2, np.float32)})
    )
    result = run(
        service.recommend_with_query(Query(item_ids=["1", "2"], exclude_ids=["5"]))
    )
    assert result == candidates
    assert search.await_args.args[0].exclude_ids == ["5", "1", "2"]


def test_recommend_with_query_without_embedding_is_empty() -> None:
    search = AsyncMock()
    service = make_service(item_index=async_ns(search=search))
    service.process_query = AsyncMock(side_effect=lambda q: q)
    service.embed_query = AsyncMock(side_effect=lambda q: q)
    assert run(service.recommend_with_query(Query())) == []
    search.assert_not_called()


def test_recommend_with_item_id_builds_query() -> None:
    service = make_service()
    service.item_id = AsyncMock(return_value=item("4", 1.0))
    service.recommend_with_query = AsyncMock(return_value=[])
    run(service.recommend_with_item_id("4", exclude_ids=["9"], limit=3))
    query = service.recommend_with_query.await_args.args[0]
    assert query.item_ids == ["4"]
    assert query.input_embeds.shape == (1, EMBEDDING_DIM)
    assert (query.exclude_ids, query.limit) == (["9"], 3)


def test_recommend_with_user_id_builds_query() -> None:
    user = UserQuery(
        user_id="1",
        history=Activity(item_id=["1"], item_text=["a"], event_value=[4]),
        target=Activity(item_id=["2"], item_text=["b"], event_value=[2]),
    )
    service = make_service()
    service.user_id = AsyncMock(return_value=user)
    service.recommend_with_query = AsyncMock(return_value=[])
    run(service.recommend_with_user_id("1", limit=7))
    query = service.recommend_with_query.await_args.args[0]
    assert query.item_ids == ["1", "2"]
    assert query.item_type_idx == [4, 2]
    assert query.limit == 7


def test_model_name_and_version() -> None:
    ref = types.SimpleNamespace(
        tag=types.SimpleNamespace(name="xfmr_rec", version="v1")
    )
    service = make_service(model_ref=ref)
    assert run(service.model_name()) == "xfmr_rec"
    assert run(service.model_version()) == "v1"
