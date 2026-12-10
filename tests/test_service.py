from __future__ import annotations

import numpy as np
import pytest
import torch
from bentoml.exceptions import BadInput

from xfmr_rec.service import (
    Activity,
    ItemQuery,
    Query,
    UserQuery,
    build_user_query,
    pad_input_embeds,
    pad_token_type_ids,
    prefix_row,
    select_item_embeds,
)
from xfmr_rec.settings import settings

DIM = 4


def test_prefix_row() -> None:
    row = {"id": "1", "text": "t", "score": 0.5}
    assert prefix_row(row, "item") == {"item_id": "1", "item_text": "t", "score": 0.5}


def test_pad_input_embeds() -> None:
    queries = [
        Query(input_embeds=np.ones((3, DIM), dtype=np.float32)),
        Query(input_embeds=np.ones((1, DIM), dtype=np.float32)),
        Query(),  # no embeds -> single zero row
    ]
    out = pad_input_embeds(queries, max_seq_length=2, embed_dim=DIM)
    assert out.shape == (3, 2, DIM)  # truncated to last 2 rows, padded to longest
    assert out[0].sum() == 2 * DIM
    assert out[1].sum() == DIM
    assert out[2].sum() == 0
    assert out.dtype == torch.float32


def test_select_item_embeds() -> None:
    items = {
        i: ItemQuery(item_id=i, embedding=np.full(DIM, n, dtype=np.float32))
        for n, i in enumerate(["a", "b", "c"])
    }
    ids, type_idx, embeds = select_item_embeds(
        ["a", "x", "b", "c"], items, max_seq_length=2, type_idx=[1, 2, 3, 4]
    )
    assert ids == ["b", "c"]  # unknown dropped, last 2 kept
    assert type_idx == [3, 4]  # type_idx follows its ids
    assert embeds is not None
    assert embeds[:, 0].tolist() == [1, 2]

    _, default_type_ids, _ = select_item_embeds(["a", "b"], items, max_seq_length=2)
    assert default_type_ids == [settings.default_type_id] * 2

    assert select_item_embeds(["x"], items, max_seq_length=2) == ([], [], None)


def test_pad_token_type_ids() -> None:
    queries = [
        Query(
            input_embeds=np.ones((3, DIM), dtype=np.float32), item_type_idx=[1, 2, 3]
        ),
        Query(input_embeds=np.ones((1, DIM), dtype=np.float32)),  # default type id
        Query(),  # no embeds -> single row, masked out by the caller
    ]
    out = pad_token_type_ids(queries, max_seq_length=2)
    assert out.tolist() == [
        [2, 3],
        [settings.default_type_id, 0],
        [settings.default_type_id, 0],
    ]

    misaligned = Query(
        input_embeds=np.ones((2, DIM), dtype=np.float32), item_type_idx=[1]
    )
    with pytest.raises(BadInput, match="aligned"):
        pad_token_type_ids([misaligned], max_seq_length=2)


def test_build_user_query() -> None:
    user = UserQuery(
        history=Activity(item_id=["1", "2"], item_text=["a", "b"], event_value=[5, 1]),
        target=Activity(item_id=["3"], item_text=["c"], event_value=[3]),
    )
    query = build_user_query(user, exclude_ids=["9"], limit=7)
    assert query.item_ids == ["1", "2", "3"]
    assert query.item_texts == ["a", "b", "c"]
    assert query.item_type_idx == [5, 1, 3]
    assert query.exclude_ids == ["9"]
    assert query.limit == 7

    empty = build_user_query(UserQuery(), None, 5)
    assert empty.item_ids == []
