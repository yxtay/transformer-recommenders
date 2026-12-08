from __future__ import annotations

from typing import TYPE_CHECKING

import datasets
import numpy as np
import pytest
from transformers import BertTokenizer

from xfmr_rec import datamodule as dm_module
from xfmr_rec.datamodule import SeqDataModule, SeqDataModuleConfig
from xfmr_rec.index import LanceIndexConfig
from xfmr_rec.ml_1m import prepare_movielens
from xfmr_rec.models import ModelConfig
from xfmr_rec.settings import settings
from xfmr_rec.trainer import LightningConfig

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Iterator

# tiny dataset for ml_1m tests
MOVIES = "1::Toy Story (1995)::Animation|Comedy\n2::Jumanji (1995)::Adventure\n"
USERS = "1::F::1::10::48067\n2::M::56::16::70072\n"
# user 1 has 5 events (ts 1..5), user 2 has 5 events (ts 1..5)
RATINGS = "".join(
    f"{u}::{m}::{3 + (t % 3)}::{t}\n"
    for u in (1, 2)
    for t, m in enumerate([1, 2, 1, 2, 1], start=1)
)

# larger dataset for datamodule tests: user u has 10 + u events on distinct items,
# so counts differ and both val and test users exist after the split
NUM_ITEMS = 20
NUM_USERS = 10
EMBEDDING_DIM = 32
BIG_MOVIES = "".join(f"{i}::Movie {i} (2000)::Drama|Comedy\n" for i in range(1, 21))
BIG_USERS = "".join(f"{u}::F::25::{u}::{10000 + u}\n" for u in range(1, 11))
BIG_RATINGS = "".join(
    f"{u}::{(u + k) % NUM_ITEMS + 1}::{3 + k % 3}::{k + 1}\n"
    for u in range(1, NUM_USERS + 1)
    for k in range(10 + u)
)


def write_ml_1m(
    root: pathlib.Path, movies: str, users: str, ratings: str
) -> pathlib.Path:
    d = root / "ml-1m"
    d.mkdir()
    (d / "movies.dat").write_text(movies, encoding="iso-8859-1")
    (d / "users.dat").write_text(users)
    (d / "ratings.dat").write_text(ratings)
    return root


@pytest.fixture(scope="session", autouse=True)
def _tmp_cwd(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Run in a scratch dir so relative defaults (lance_db, lightning_logs, mlruns) don't leak.

    BentoML's model store is moved there too; it is resolved lazily, so this must
    run before the first store access.
    """
    cwd = tmp_path_factory.mktemp("cwd")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        mp.setenv("BENTOML_HOME", str(cwd / "bentoml"))
        # the CLI's MLflow logger would otherwise report to a real tracking server
        mp.delenv("MLFLOW_TRACKING_URI", raising=False)
        yield


@pytest.fixture
def src_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    return write_ml_1m(tmp_path, MOVIES, USERS, RATINGS)


class FakeSentenceTransformer:
    """Offline stand-in that returns random embeddings instead of downloading."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(0)
        return rng.standard_normal((len(texts), EMBEDDING_DIM)).astype(np.float32)


@pytest.fixture(scope="module")
def offline_datasets(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        # avoid downloading the sentence-transformer model
        mp.setattr(dm_module, "SentenceTransformer", FakeSentenceTransformer)
        # keep the HF datasets cache hermetic
        cache = tmp_path_factory.mktemp("hf_cache")
        mp.setattr(datasets.config, "HF_DATASETS_CACHE", str(cache))
        yield


@pytest.fixture(scope="module")
def datamodule(
    tmp_path_factory: pytest.TempPathFactory, offline_datasets: None
) -> SeqDataModule:
    root = write_ml_1m(
        tmp_path_factory.mktemp("ml_1m"), BIG_MOVIES, BIG_USERS, BIG_RATINGS
    )
    prepare_movielens(str(root))
    config = SeqDataModuleConfig(
        data_dir=str(root),
        items_parquet=str(root / "ml-1m" / "items.parquet"),
        users_parquet=str(root / "ml-1m" / "users.parquet"),
        num_workers=0,
        batch_size=2,
    )
    dm = SeqDataModule(config)
    dm.setup()
    return dm


@pytest.fixture(scope="session")
def model_config(tmp_path_factory: pytest.TempPathFactory) -> ModelConfig:
    """Tiny fully-specified config with a local tokenizer, so nothing is downloaded."""
    tokenizer_dir = tmp_path_factory.mktemp("tokenizer")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab_file = tokenizer_dir / "vocab.txt"
    vocab_file.write_text("\n".join(vocab))
    BertTokenizer(str(vocab_file)).save_pretrained(tokenizer_dir)
    return ModelConfig(
        vocab_size=len(vocab),
        hidden_size=EMBEDDING_DIM,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_seq_length=32,
        pretrained_model_name=str(tokenizer_dir),
    )


def make_lightning_config(
    model_config: ModelConfig, lance_path: pathlib.Path | str, top_k: int = 5
) -> LightningConfig:
    """Tiny ``LightningConfig`` whose Lance indexes live under ``lance_path``."""
    return LightningConfig(
        **model_config.model_dump(),
        items_config=LanceIndexConfig(
            lancedb_path=str(lance_path),
            table_name=settings.items_table_name,
            embedding_col="embedding",
        ),
        users_config=LanceIndexConfig(
            lancedb_path=str(lance_path), table_name=settings.users_table_name
        ),
        top_k=top_k,
    )
