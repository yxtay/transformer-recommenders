from __future__ import annotations

from typing import TYPE_CHECKING

import lightning as lp
import lightning.pytorch.callbacks as lp_callbacks
import pytest
import torch

from tests.conftest import NUM_ITEMS, make_lightning_config
from xfmr_rec.losses import LOSS_CLASSES
from xfmr_rec.models import RecommenderModel
from xfmr_rec.settings import settings
from xfmr_rec.trainer import LightningConfig, RecommenderLightningModule

if TYPE_CHECKING:
    import pathlib

    from xfmr_rec.datamodule import SeqDataModule
    from xfmr_rec.models import ModelConfig

TOP_K = 5


@pytest.fixture(scope="module")
def module(
    datamodule: SeqDataModule,
    model_config: ModelConfig,
    tmp_path_factory: pytest.TempPathFactory,
) -> RecommenderLightningModule:
    """Module with indexes built in a tmp dir instead of the repo's ``lance_db``."""
    config = make_lightning_config(
        model_config, tmp_path_factory.mktemp("lance_db"), TOP_K
    )
    lit = RecommenderLightningModule(config)
    lit.items_dataset = datamodule.items_dataset
    lit.configure_model()
    lit.items_index.index_data(datamodule.items_dataset.data.table)
    lit.users_index.index_data(datamodule.users_dataset.data.table)
    return lit


def test_configure_model(module: RecommenderLightningModule) -> None:
    assert isinstance(module.model, RecommenderModel)
    assert module.model.embeddings is not None
    assert module.loss_fns is not None
    assert len(module.loss_fns) == len(LOSS_CLASSES)


def test_configure_model_without_trainer_warns_and_skips_embeddings(
    model_config: ModelConfig,
) -> None:
    lit = RecommenderLightningModule(LightningConfig(**model_config.model_dump()))
    lit.configure_model()  # no trainer/datamodule attached
    assert lit.model is not None
    assert lit.model.embeddings is None


def test_compute_losses(
    module: RecommenderLightningModule, datamodule: SeqDataModule
) -> None:
    batch = next(iter(datamodule.train_dataloader()))
    out = module.compute_losses(batch)

    for loss_class in LOSS_CLASSES:
        name = f"loss/{loss_class.__name__}"
        assert torch.isfinite(out[name])
        assert out[f"{name}Mean"].item() == pytest.approx(
            out[name].item() / out["batch/positive_non_zero"], rel=1e-3
        )
    assert out["batch/size"] == batch["history_item_idx"].shape[0]
    assert 0 < out["batch/attention_density"] <= 1
    assert 0 < out["batch/positive_density"] <= 1
    assert "logits/pos/mean" in out


def test_training_step_returns_configured_loss_with_grad(
    module: RecommenderLightningModule, datamodule: SeqDataModule
) -> None:
    module.zero_grad()
    batch = next(iter(datamodule.train_dataloader()))
    loss = module.training_step(batch)
    assert loss.requires_grad
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in module.model.parameters()
        if p.requires_grad
    )


def test_recommend_excludes_ids_and_respects_limit(
    module: RecommenderLightningModule,
) -> None:
    recs = module.recommend(["1", "2", "3"], limit=4, exclude_ids=["1", "2", "3"])
    ids = recs["id"].to_pylist()
    assert len(ids) == 4
    assert not {"1", "2", "3"} & set(ids)
    assert len(module.recommend(["1"])) == TOP_K  # default limit = config.top_k


def test_predict_step_excludes_history(
    module: RecommenderLightningModule, datamodule: SeqDataModule
) -> None:
    row = next(iter(datamodule.val_dataloader()))
    history = row["history"]["item_id"].tolist()
    recs = module.predict_step(row)
    # the tiny catalogue may have fewer than TOP_K items left after exclusion
    assert len(recs) == min(TOP_K, NUM_ITEMS - len(set(history)))
    assert not set(history) & set(recs["id"].to_pylist())


@pytest.mark.parametrize("stage", ["val", "test"])
def test_compute_metrics_prefixes_stage(
    module: RecommenderLightningModule, datamodule: SeqDataModule, stage: str
) -> None:
    loader = (
        datamodule.val_dataloader() if stage == "val" else datamodule.test_dataloader()
    )
    metrics = module.compute_metrics(next(iter(loader)), stage=stage)
    assert f"{stage}/retrieval_normalized_dcg" in metrics
    assert all(key.startswith(f"{stage}/") for key in metrics)


def test_state_dict_omits_item_embeddings(module: RecommenderLightningModule) -> None:
    state = module.state_dict()
    assert "model.embeddings.weight" not in state
    assert any(key.startswith("model.model.") for key in state)


def test_configure_optimizers(model_config: ModelConfig) -> None:
    config = LightningConfig(
        **model_config.model_dump(), learning_rate=0.5, weight_decay=0.25
    )
    lit = RecommenderLightningModule(config)
    lit.configure_model()
    optimizer = lit.configure_optimizers()
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["lr"] == 0.5
    assert optimizer.defaults["weight_decay"] == 0.25


def test_configure_callbacks(module: RecommenderLightningModule) -> None:
    checkpoint, early_stop = module.configure_callbacks()
    assert isinstance(checkpoint, lp_callbacks.ModelCheckpoint)
    assert isinstance(early_stop, lp_callbacks.EarlyStopping)
    assert checkpoint.monitor == early_stop.monitor == settings.metric_name


def test_example_input_array(module: RecommenderLightningModule) -> None:
    (example,) = module.example_input_array
    assert example.shape == (2, 1)
    assert module(example)["sentence_embedding"].shape[0] == 2


def test_save_and_reload(
    module: RecommenderLightningModule, tmp_path: pathlib.Path
) -> None:
    module.save(tmp_path)
    assert (tmp_path / settings.lance_db_path).is_dir()
    loaded = RecommenderModel.load(str(tmp_path / settings.transformer_path))
    assert loaded.config.hidden_size == module.config.hidden_size


class ModeProbe(lp.Callback):
    """Record whether the BERT encoder and its dropouts are in training mode."""

    def __init__(self) -> None:
        self.training: list[bool] = []

    def on_train_batch_start(
        self, trainer: lp.Trainer, pl_module: lp.LightningModule, *_: object
    ) -> None:
        bert = pl_module.model.model[0].auto_model
        dropouts = [m for m in bert.modules() if isinstance(m, torch.nn.Dropout)]
        self.training += [bert.training, *(m.training for m in dropouts)]


def test_fit_one_batch(
    model_config: ModelConfig, datamodule: SeqDataModule, tmp_path: pathlib.Path
) -> None:
    lit = RecommenderLightningModule(
        make_lightning_config(model_config, tmp_path / "lance", TOP_K)
    )
    probe = ModeProbe()
    trainer = lp.Trainer(
        callbacks=[probe],
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(lit, datamodule=datamodule)
    # SentenceTransformer is built in eval mode; training must re-enable dropout
    assert probe.training
    assert all(probe.training)
    assert trainer.callback_metrics[settings.metric_name] >= 0


def test_stages_with_best_checkpoint(
    model_config: ModelConfig, datamodule: SeqDataModule, tmp_path: pathlib.Path
) -> None:
    lit = RecommenderLightningModule(
        make_lightning_config(model_config, tmp_path / "lance", TOP_K)
    )
    trainer = lp.Trainer(
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        limit_test_batches=1,
        limit_predict_batches=1,
        logger=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(lit, datamodule=datamodule)
    ckpt_path = trainer.checkpoint_callback.best_model_path
    assert ckpt_path

    val = trainer.validate(ckpt_path="best", datamodule=datamodule)[0]
    test = trainer.test(ckpt_path="best", datamodule=datamodule)[0]
    preds = trainer.predict(ckpt_path="best", datamodule=datamodule)
    assert settings.metric_name in val
    assert "test/retrieval_normalized_dcg" in test
    assert preds
