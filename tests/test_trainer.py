import torch

from xfmr_rec.models import ModelConfig
from xfmr_rec.trainer import LightningConfig, RecommenderLightningModule


def test_model_forward(datamodule, model_config: ModelConfig) -> None:
    config = LightningConfig(**model_config.model_dump())
    module = RecommenderLightningModule(config)
    module.items_dataset = datamodule.items_dataset
    module.configure_model()

    batch = next(iter(datamodule.train_dataloader()))
    output = module(batch["history_item_idx"])
    assert "sentence_embedding" in output
    assert "token_embeddings" in output


def test_training_step(datamodule, model_config: ModelConfig) -> None:
    config = LightningConfig(**model_config.model_dump())
    module = RecommenderLightningModule(config)
    module.items_dataset = datamodule.items_dataset
    module.configure_model()

    batch = next(iter(datamodule.train_dataloader()))
    loss = module.training_step(batch)
    assert isinstance(loss, torch.Tensor)
    assert loss.item() >= 0


def test_validation_step(datamodule, model_config: ModelConfig) -> None:
    config = LightningConfig(**model_config.model_dump())
    module = RecommenderLightningModule(config)
    module.items_dataset = datamodule.items_dataset
    module.configure_model()
    module.items_index.index_data(datamodule.items_dataset.data.table)
    module.users_index.index_data(datamodule.users_dataset.data.table)

    val_batch = next(iter(datamodule.val_dataloader()))
    # Validation step expects a single row from the dataloader in this implementation
    metrics = module.validation_step(val_batch)
    assert "val/retrieval_normalized_dcg" in metrics
