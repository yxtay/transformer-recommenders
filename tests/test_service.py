from __future__ import annotations

import numpy as np
import torch

from xfmr_rec.service import (
    Activity,
    ItemQuery,
    Query,
    UserQuery,
    build_user_query,
    pad_input_embeds,
    prefix_row,
    select_item_embeds,
)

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
    ids, embeds = select_item_embeds(["a", "x", "b", "c"], items, max_seq_length=2)
    assert ids == ["b", "c"]  # unknown dropped, last 2 kept
    assert embeds is not None
    assert embeds[:, 0].tolist() == [1, 2]

    assert select_item_embeds(["x"], items, max_seq_length=2) == ([], None)


def test_build_user_query() -> None:
    user = UserQuery(
        history=Activity(item_id=["1", "2"], item_text=["a", "b"]),
        target=Activity(item_id=["3"], item_text=["c"]),
    )
    query = build_user_query(user, exclude_ids=["9"], limit=7)
    assert query.item_ids == ["1", "2", "3"]
    assert query.item_texts == ["a", "b", "c"]
    assert query.exclude_ids == ["9"]
    assert query.limit == 7

    empty = build_user_query(UserQuery(), None, 5)
    assert empty.item_ids == []
