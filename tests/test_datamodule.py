def test_data_module(datamodule) -> None:
    assert datamodule.items_dataset is not None
    assert datamodule.users_dataset is not None

    batch = next(iter(datamodule.train_dataloader()))
    assert "history_item_idx" in batch
    assert "pos_item_idx" in batch
    assert "neg_item_idx" in batch
    assert batch["history_item_idx"].shape[0] == 2
