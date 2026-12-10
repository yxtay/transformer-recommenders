from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.conftest import EMBEDDING_DIM, NUM_ITEMS, NUM_USERS
from xfmr_rec.datamodule import SeqDataConfig, SeqDataModule, SeqDataset

if TYPE_CHECKING:
    import datasets


def test_data_module(datamodule: SeqDataModule) -> None:
    assert datamodule.items_dataset is not None
    assert datamodule.users_dataset is not None

    batch = next(iter(datamodule.train_dataloader()))
    assert "history_item_idx" in batch
    assert "pos_item_idx" in batch
    assert "neg_item_idx" in batch
    assert batch["history_item_idx"].shape[0] == 2


def test_items_and_users_datasets(datamodule: SeqDataModule) -> None:
    assert datamodule.items_dataset is not None
    assert datamodule.users_dataset is not None
    assert len(datamodule.items_dataset) == NUM_ITEMS
    assert len(datamodule.users_dataset) == NUM_USERS
    assert len(datamodule.items_dataset[0]["embedding"]) == EMBEDDING_DIM


def test_seq_dataset_lookups(datamodule: SeqDataModule) -> None:
    train = datamodule.train_dataset
    assert train is not None
    # idx 0 is reserved for padding; items map to 1..N in dataset order
    assert sorted(train.all_idx) == list(range(1, NUM_ITEMS + 1))
    assert train.id2idx["1"] == 1
    assert train.id2idx[str(NUM_ITEMS)] == NUM_ITEMS
    assert len(train) == NUM_USERS
    assert train.item_texts[0] == datamodule.items_dataset["text"][0]


def test_seq_dataset_getitem(datamodule: SeqDataModule) -> None:
    train = datamodule.train_dataset
    assert train is not None
    for i in range(len(train)):
        history = set(train.events_dataset[i]["history_item_idx"].tolist())
        ex = train[i]
        n = len(ex["history_item_idx"])
        assert n > 0
        assert len(ex["pos_item_idx"]) == len(ex["neg_item_idx"]) == n
        # ratings are aligned with history items and are real ratings (1-5)
        assert len(ex["history_type_idx"]) == n
        assert ((ex["history_type_idx"] >= 1) & (ex["history_type_idx"] <= 5)).all()
        assert len(ex["history_item_text"]) == n
        assert len(ex["pos_item_text"]) == n
        assert len(ex["neg_item_text"]) == n
        assert set(ex["history_item_idx"].tolist()) <= history
        assert set(ex["pos_item_idx"].tolist()) <= history
        # negatives are never items the user interacted with in training
        assert not set(ex["neg_item_idx"].tolist()) & history
        assert (ex["neg_item_idx"] > 0).all()


def test_positive_is_later_in_history(datamodule: SeqDataModule) -> None:
    train = datamodule.train_dataset
    assert train is not None
    row = train.events_dataset[0]["history_item_idx"].tolist()
    ex = train[0]
    # items are distinct per user, so position lookups are unambiguous
    for h, p in zip(
        ex["history_item_idx"].tolist(), ex["pos_item_idx"].tolist(), strict=False
    ):
        assert row.index(p) > row.index(h)


def test_pos_lookahead(datamodule: SeqDataModule) -> None:
    assert datamodule.items_dataset is not None
    assert datamodule.users_dataset is not None
    train = SeqDataset(
        SeqDataConfig(pos_lookahead=1),
        items_dataset=datamodule.items_dataset,
        events_dataset=datamodule.users_dataset,
    )
    row = train.events_dataset[0]["history_item_idx"].tolist()
    ex = train[0]
    # lookahead of 1 means the positive is the immediate next item
    for h, p in zip(
        ex["history_item_idx"].tolist(), ex["pos_item_idx"].tolist(), strict=False
    ):
        assert row.index(p) == row.index(h) + 1


def test_long_history_is_chunked(datamodule: SeqDataModule) -> None:
    assert datamodule.items_dataset is not None
    assert datamodule.users_dataset is not None
    full = datamodule.train_dataset
    assert full is not None
    train = SeqDataset(
        SeqDataConfig(max_seq_length=4),
        items_dataset=datamodule.items_dataset,
        events_dataset=datamodule.users_dataset,
    )
    expected = sum(
        (len(row["history_item_idx"]) - 1) // 4 + 1 for row in full.events_dataset
    )
    assert len(train) == expected > NUM_USERS
    assert all(len(train[i]["history_item_idx"]) <= 4 for i in range(len(train)))


def test_collate_pads_to_longest(datamodule: SeqDataModule) -> None:
    train = datamodule.train_dataset
    assert train is not None
    examples = [train[i] for i in range(3)]
    lengths = [len(ex["history_item_idx"]) for ex in examples]
    assert len(set(lengths)) > 1  # users have different history lengths

    batch = train.collate(examples)
    for key in ("history_item_idx", "history_type_idx", "pos_item_idx", "neg_item_idx"):
        assert batch[key].shape == (3, max(lengths))
        assert batch[key].dtype == examples[0][key].dtype
    for i, n in enumerate(lengths):
        assert torch.equal(
            batch["history_item_idx"][i, :n], examples[i]["history_item_idx"]
        )
        # padding is idx 0
        assert (batch["history_item_idx"][i, n:] == 0).all()
        # rating 0 is the padding token type
        assert torch.equal(
            batch["history_type_idx"][i, :n], examples[i]["history_type_idx"]
        )
        assert (batch["history_type_idx"][i, n:] == 0).all()
    # text fields stay as per-example lists
    assert batch["history_item_text"] == [ex["history_item_text"] for ex in examples]


def test_train_dataloader_batches(datamodule: SeqDataModule) -> None:
    loader = datamodule.train_dataloader()
    batches = list(loader)
    assert len(batches) == NUM_USERS // 2
    for batch in batches:
        assert batch["history_item_idx"].shape[0] == 2
        assert (
            batch["history_item_idx"].shape
            == batch["pos_item_idx"].shape
            == batch["neg_item_idx"].shape
        )


def _ids(dataset: datasets.Dataset) -> set[str]:
    return set(dataset["id"])


def test_split_masks(datamodule: SeqDataModule) -> None:
    assert datamodule.users_dataset is not None
    assert datamodule.val_dataset is not None
    assert datamodule.test_dataset is not None
    assert datamodule.predict_dataset is not None
    all_ids = _ids(datamodule.users_dataset)

    val = datamodule.val_dataset
    test = datamodule.test_dataset
    assert all(val["is_val"])
    assert all(test["is_test"])
    assert len(val) > 0
    assert len(test) > 0
    # every user has non-train events and lands in exactly one of val/test
    assert not _ids(val) & _ids(test)
    assert _ids(val) | _ids(test) == all_ids
    assert _ids(datamodule.predict_dataset) == all_ids
    assert all(datamodule.predict_dataset["is_predict"])


@pytest.mark.parametrize("name", ["val", "test", "predict"])
def test_eval_dataloaders(datamodule: SeqDataModule, name: str) -> None:
    dataset = getattr(datamodule, f"{name}_dataset")
    loader = getattr(datamodule, f"{name}_dataloader")()
    rows = list(loader)
    assert len(rows) == len(dataset)
    assert "history" in rows[0]
    assert "target" in rows[0]


def test_setup_stage_limits_datasets(
    datamodule: SeqDataModule, offline_datasets: None
) -> None:
    dm = SeqDataModule(datamodule.config)
    dm.items_dataset = datamodule.items_dataset
    dm.setup("test")
    assert dm.test_dataset is not None
    assert dm.val_dataset is None
