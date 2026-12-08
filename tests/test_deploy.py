"""Offline end-to-end: fit with the CLI -> save to BentoML -> serve -> smoke test."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

import polars as pl
import pytest
from bentoml._internal.configuration.containers import BentoMLContainer

from tests.conftest import BIG_MOVIES, BIG_RATINGS, BIG_USERS, write_ml_1m
from xfmr_rec.deploy import smoke_test
from xfmr_rec.ml_1m import prepare_movielens
from xfmr_rec.service import ItemQuery, Service, UserQuery
from xfmr_rec.trainer import LightningCLI, RecommenderLightningModule

if TYPE_CHECKING:
    import lightning.pytorch.cli as lp_cli

    from xfmr_rec.models import ModelConfig


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    root = write_ml_1m(
        tmp_path_factory.mktemp("ml_1m"), BIG_MOVIES, BIG_USERS, BIG_RATINGS
    )
    prepare_movielens(str(root))
    # an existing archive and unpacked dir make prepare_data skip the download
    (root / "ml-1m.zip").touch()
    return root


@pytest.fixture(scope="module")
def fitted(
    data_dir: pathlib.Path,
    model_config: ModelConfig,
    offline_datasets: None,  # noqa: ARG001
    tmp_path_factory: pytest.TempPathFactory,
) -> lp_cli.LightningCLI:
    args = {
        "trainer": {
            "accelerator": "cpu",
            "precision": "32-true",
            "limit_train_batches": 1,
            "limit_val_batches": 1,
            "enable_progress_bar": False,
            "default_root_dir": str(tmp_path_factory.mktemp("fit")),
        },
        "data": {
            "config": {
                "data_dir": str(data_dir),
                "items_parquet": str(data_dir / "ml-1m" / "items.parquet"),
                "users_parquet": str(data_dir / "ml-1m" / "users.parquet"),
                # Lightning refuses to log hparams that differ between data and model
                "pretrained_model_name": model_config.pretrained_model_name,
                "num_workers": 0,
                "batch_size": 2,
            }
        },
        "model": {"config": {**model_config.model_dump(), "top_k": 5}},
    }
    return LightningCLI().main({"fit": args})


def test_save_model_and_serve(
    fitted: lp_cli.LightningCLI, data_dir: pathlib.Path
) -> None:
    """The saved artifacts load in the BentoML service and answer every endpoint."""
    # guard: the store is cached per process, so it must already be the scratch one
    assert BentoMLContainer.bentoml_home.get() == str(pathlib.Path.cwd() / "bentoml")
    LightningCLI().save_model(trainer=fitted.trainer)

    items = pl.read_parquet(data_dir / "ml-1m" / "items.parquet")
    users = pl.read_parquet(data_dir / "ml-1m" / "users.parquet")
    smoke_test(
        Service,
        example_item=ItemQuery(
            item_id="1", item_text=items.filter(pl.col("id") == "1")["text"][0]
        ),
        example_user=UserQuery(
            user_id="1", user_text=users.filter(pl.col("id") == "1")["text"][0]
        ),
    )


# deploy restores the checkpoint into a temp dirpath on purpose
@pytest.mark.filterwarnings("ignore:The dirpath has changed from:UserWarning")
@pytest.mark.parametrize("stage", ["validate", "test", "predict"])
def test_prepare_trainer_from_checkpoint(
    fitted: lp_cli.LightningCLI, stage: str
) -> None:
    ckpt_path = fitted.trainer.checkpoint_callback.best_model_path
    assert ckpt_path
    trainer = LightningCLI().prepare_trainer(ckpt_path=ckpt_path, stage=stage)
    assert trainer.state.finished
    # every stage must have indexed the data, even when it yields no metrics
    assert trainer.lightning_module.items_index.table is not None
    if stage != "predict":
        assert (
            f"{'val' if stage == 'validate' else stage}/retrieval_normalized_dcg"
            in (trainer.callback_metrics)
        )


def test_load_from_cli_checkpoint(fitted: lp_cli.LightningCLI) -> None:
    ckpt_path = fitted.trainer.checkpoint_callback.best_model_path
    loaded = RecommenderLightningModule.load_from_checkpoint(ckpt_path)
    assert loaded.config == fitted.trainer.lightning_module.config
