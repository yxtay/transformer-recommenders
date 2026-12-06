from __future__ import annotations

from typing import TYPE_CHECKING

import datasets
import lightning as lp
import pyarrow.compute as pc
import torch
import torch.utils.data as torch_data
from sentence_transformers import SentenceTransformer

from xfmr_rec.data import (
    SeqBatch,
    SeqDataConfig,
    SeqDataset,
    SeqExample,
    download_unpack_data,
    prepare_movielens,
)
from xfmr_rec.params import (
    DATA_DIR,
    ITEMS_PARQUET,
    MOVIELENS_1M_URL,
    PRETRAINED_MODEL_NAME,
    USERS_PARQUET,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class SeqDataModuleConfig(SeqDataConfig):
    data_dir: str = DATA_DIR
    items_parquet: str = ITEMS_PARQUET
    users_parquet: str = USERS_PARQUET

    pretrained_model_name: str = PRETRAINED_MODEL_NAME
    batch_size: int = 32
    num_workers: int = 1


class SeqDataModule(lp.LightningDataModule):
    def __init__(self, config: SeqDataModuleConfig) -> None:
        super().__init__()
        self.config = SeqDataModuleConfig.model_validate(config)
        self.save_hyperparameters(self.config.model_dump())

        self.items_dataset: datasets.Dataset | None = None
        self.users_dataset: datasets.Dataset | None = None
        self.train_dataset: SeqDataset | None = None
        self.val_dataset: datasets.Dataset | None = None
        self.test_dataset: datasets.Dataset | None = None
        self.predict_dataset: datasets.Dataset | None = None

    def prepare_data(self, *, overwrite: bool = False) -> None:
        """Download and prepare MovieLens artifacts for the sequence data module.

        This method acquires a file lock to avoid concurrent downloads and
        calls :func:`xfmr_rec.data.prepare_movielens` to create the processed
        parquet artifacts.

        Args:
            overwrite: If True, force re-download and re-processing of the dataset.
        """
        from filelock import FileLock

        data_dir = self.config.data_dir
        with FileLock(f"{data_dir}.lock"):
            download_unpack_data(MOVIELENS_1M_URL, data_dir, overwrite=overwrite)
            prepare_movielens(data_dir, overwrite=overwrite)

    def setup(self, stage: str | None = None) -> None:
        """Prepare datasets for the specified stage.

        This method loads item and user parquet files, computes embeddings for
        items if necessary, and constructs train/val/test datasets as
        :class:`SeqDataset` or :class:`datasets.Dataset` depending on the split.

        Args:
            stage: Optional stage indicator such as 'fit', 'validate', 'test',
                or 'predict'. If None, prepares all datasets.
        """
        if self.items_dataset is None:
            model = SentenceTransformer(self.config.pretrained_model_name)
            self.items_dataset = datasets.Dataset.from_parquet(
                self.config.items_parquet
            ).map(
                lambda batch: {"embedding": model.encode(batch["item_text"])},
                batched=True,
            )

        if self.users_dataset is None:
            self.users_dataset = datasets.Dataset.from_parquet(
                self.config.users_parquet
            )

        if self.train_dataset is None:
            assert self.items_dataset is not None
            train_dataset: datasets.Dataset = datasets.Dataset.from_parquet(
                self.config.users_parquet, filters=pc.field("is_train")
            )
            self.train_dataset = SeqDataset(
                self.config,
                items_dataset=self.items_dataset,
                events_dataset=train_dataset,
            )

        if self.val_dataset is None and stage in {"fit", "validate", None}:
            self.val_dataset = datasets.Dataset.from_parquet(
                self.config.users_parquet, filters=pc.field("is_val")
            ).with_format("numpy")

        if self.test_dataset is None and stage in {"test", None}:
            self.test_dataset = datasets.Dataset.from_parquet(
                self.config.users_parquet, filters=pc.field("is_test")
            ).with_format("numpy")

        if self.predict_dataset is None:
            self.predict_dataset = datasets.Dataset.from_parquet(
                self.config.users_parquet, filters=pc.field("is_predict")
            ).with_format("numpy")

    def get_dataloader(
        self,
        dataset: datasets.Dataset | SeqDataset,
        *,
        shuffle: bool = False,
        batch_size: int | None = None,
        collate_fn: Callable[[list[SeqExample]], SeqBatch] | None = None,
    ) -> torch_data.DataLoader[dict[str, torch.Tensor]]:
        """Create a PyTorch DataLoader from a HuggingFace dataset.

        Args:
            dataset: The dataset to wrap.
            shuffle: Whether to shuffle the dataset each epoch.
            batch_size: Batch size to use for the DataLoader. If None, uses
                the configured batch size.
            collate_fn: Optional collate function applied to each batch.

        Returns:
            A configured :class:`torch.utils.data.DataLoader` instance.
        """
        return torch_data.DataLoader(
            dataset,
            shuffle=shuffle,
            batch_size=batch_size,
            collate_fn=collate_fn,
            num_workers=self.config.num_workers,
            multiprocessing_context="spawn" if self.config.num_workers > 0 else None,
            persistent_workers=self.config.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self) -> torch_data.DataLoader[dict[str, torch.Tensor]]:
        assert self.train_dataset is not None
        return self.get_dataloader(
            self.train_dataset,
            shuffle=True,
            batch_size=self.config.batch_size,
            collate_fn=self.train_dataset.collate,
        )

    def val_dataloader(self) -> torch_data.DataLoader[dict[str, torch.Tensor]]:
        assert self.val_dataset is not None
        return self.get_dataloader(self.val_dataset)

    def test_dataloader(self) -> torch_data.DataLoader[dict[str, torch.Tensor]]:
        assert self.test_dataset is not None
        return self.get_dataloader(self.test_dataset)

    def predict_dataloader(self) -> torch_data.DataLoader[dict[str, torch.Tensor]]:
        assert self.predict_dataset is not None
        return self.get_dataloader(self.predict_dataset)
