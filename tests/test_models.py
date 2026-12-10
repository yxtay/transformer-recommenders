from __future__ import annotations

from typing import TYPE_CHECKING

import datasets
import pytest
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer import modules as st_modules
from transformers import BertModel

from tests.conftest import EMBEDDING_DIM
from xfmr_rec.models import (
    ModelConfig,
    RecommenderModel,
    init_bert,
    init_sent_transformer,
)
from xfmr_rec.settings import settings

if TYPE_CHECKING:
    import pathlib

NUM_ITEMS = 5
ITEM_IDS = [f"m{i}" for i in range(1, NUM_ITEMS + 1)]


@pytest.fixture(scope="module")
def items_dataset() -> datasets.Dataset:
    generator = torch.Generator().manual_seed(0)
    embeddings = torch.randn(NUM_ITEMS, EMBEDDING_DIM, generator=generator)
    return datasets.Dataset.from_dict(
        {"id": ITEM_IDS, "embedding": embeddings.tolist()}
    )


@pytest.fixture(scope="module")
def model(
    model_config: ModelConfig, items_dataset: datasets.Dataset
) -> RecommenderModel:
    torch.manual_seed(0)
    rec_model = RecommenderModel(model_config)
    rec_model.configure_embeddings(items_dataset)
    rec_model.eval()
    return rec_model


def test_init_bert(model_config: ModelConfig) -> None:
    bert = init_bert(model_config)
    assert isinstance(bert, BertModel)
    assert bert.config.hidden_size == EMBEDDING_DIM
    assert bert.config.num_hidden_layers == 1
    assert bert.config.max_position_embeddings == model_config.max_seq_length
    assert bert.config.is_decoder
    assert bert.config.type_vocab_size == model_config.type_vocab_size == 6
    assert bert.pooler is None
    assert bert.config.hidden_dropout_prob == model_config.dropout_prob
    assert bert.config.attention_probs_dropout_prob == model_config.dropout_prob


@pytest.mark.parametrize("is_normalized", [False, True])
def test_init_sent_transformer(
    model_config: ModelConfig, *, is_normalized: bool
) -> None:
    config = model_config.model_copy(
        update={"is_normalized": is_normalized, "pooling_mode": "max"}
    )
    st = init_sent_transformer(config)
    assert isinstance(st, SentenceTransformer)
    assert st[1].pooling_mode == "max"
    assert isinstance(st[-1], st_modules.Normalize) == is_normalized
    assert st.get_embedding_dimension() == EMBEDDING_DIM


def test_configure_embeddings(
    model: RecommenderModel, items_dataset: datasets.Dataset
) -> None:
    assert model.embeddings is not None
    assert model.embeddings.weight.shape == (NUM_ITEMS + 1, EMBEDDING_DIM)
    assert not model.embeddings.weight.requires_grad
    assert model.embeddings.weight[0].abs().sum() == 0  # padding row
    torch.testing.assert_close(
        model.embeddings.weight[1:],
        torch.as_tensor(items_dataset["embedding"], dtype=torch.float32),
    )
    assert model.id2idx is not None
    assert model.id2idx.to_dict() == {
        item_id: i + 1 for i, item_id in enumerate(ITEM_IDS)
    }


def test_forward_output_shapes(model: RecommenderModel) -> None:
    item_idx = torch.tensor([[1, 2, 3], [0, 4, 5]])
    with torch.no_grad():
        out = model(item_idx)
    assert out["sentence_embedding"].shape == (2, EMBEDDING_DIM)
    assert out["token_embeddings"].shape == (2, 3, EMBEDDING_DIM)
    # padding (idx 0) is masked out
    assert out["attention_mask"].tolist() == [[1, 1, 1], [0, 1, 1]]


def test_forward_idx_matches_embeds(model: RecommenderModel) -> None:
    item_idx = torch.tensor([[1, 2, 3]])
    assert model.embeddings is not None
    with torch.no_grad():
        from_idx = model(item_idx)["sentence_embedding"]
        from_embeds = model(item_embeds=model.embeddings(item_idx))[
            "sentence_embedding"
        ]
    torch.testing.assert_close(from_idx, from_embeds)


def test_forward_truncates_to_max_seq_length(model: RecommenderModel) -> None:
    long_idx = torch.tensor([[1, 2, 3, 4, 5] * 8])  # 40 > max_seq_length 32
    assert model.max_seq_length == 32
    with torch.no_grad():
        out = model(long_idx)
        tail = model(long_idx[:, -32:])
    assert out["token_embeddings"].shape[1] == 32
    torch.testing.assert_close(out["sentence_embedding"], tail["sentence_embedding"])


def test_forward_requires_input(model: RecommenderModel) -> None:
    with pytest.raises(ValueError, match="item_idx"):
        model()


def test_encode_drops_unknown_ids(model: RecommenderModel) -> None:
    with torch.no_grad():
        full = model.encode(["m1", "m2"])
        with_unknown = model.encode(["m1", "unknown", "m2"])
    assert full.shape == (EMBEDDING_DIM,)
    torch.testing.assert_close(full, with_unknown)


def test_forward_token_type_ids(model: RecommenderModel) -> None:
    item_idx = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        default = model(item_idx)["sentence_embedding"]
        explicit = model(
            item_idx, token_type_ids=torch.full((1, 3), settings.default_type_id)
        )["sentence_embedding"]
        other = model(item_idx, token_type_ids=torch.tensor([[1, 2, 3]]))[
            "sentence_embedding"
        ]
    torch.testing.assert_close(default, explicit)
    assert not torch.allclose(default, other)


def test_forward_truncates_token_type_ids(model: RecommenderModel) -> None:
    long_idx = torch.tensor([[1, 2, 3, 4, 5] * 8])  # 40 > max_seq_length 32
    type_idx = torch.tensor([[1, 2, 3, 4, 5] * 8])
    with torch.no_grad():
        out = model(long_idx, token_type_ids=type_idx)
        tail = model(long_idx[:, -32:], token_type_ids=type_idx[:, -32:])
    torch.testing.assert_close(out["sentence_embedding"], tail["sentence_embedding"])


def test_encode_type_idx(model: RecommenderModel) -> None:
    with torch.no_grad():
        default = model.encode(["m1", "m2"])
        rated = model.encode(["m1", "m2"], [1, 2])
        with_unknown = model.encode(["m1", "unknown", "m2"], [1, 4, 2])
    assert not torch.allclose(default, rated)
    # type_idx of dropped unknown ids are dropped with them
    torch.testing.assert_close(rated, with_unknown)
    with pytest.raises(ValueError, match="aligned"):
        model.encode(["m1", "m2"], [1])


def test_compute_embeds_uses_history_type_idx(model: RecommenderModel) -> None:
    history = torch.tensor([[1, 2, 3]])
    pos = torch.tensor([[2, 3, 4]])
    neg = torch.tensor([[4, 5, 1]])
    with torch.no_grad():
        low = model.compute_embeds(history, torch.tensor([[1, 1, 1]]), pos, neg)
        high = model.compute_embeds(history, torch.tensor([[5, 5, 5]]), pos, neg)
    assert not torch.allclose(low["query_embed"], high["query_embed"])


def test_compute_embeds(model: RecommenderModel) -> None:
    history = torch.tensor([[1, 2, 0], [3, 4, 5]])
    pos = torch.tensor([[2, 3, 0], [4, 5, 1]])
    neg = torch.tensor([[5, 5, 0], [1, 2, 3]])
    type_idx = torch.tensor([[5, 1, 0], [3, 4, 2]])
    with torch.no_grad():
        out = model.compute_embeds(history, type_idx, pos, neg)
    assert out["attention_mask"].tolist() == [[True, True, False], [True] * 3]
    # 5 valid history positions, all with a non-padding positive
    assert out["positive_mask"].all()
    assert out["query_embed"].shape == (5, EMBEDDING_DIM)
    # candidates = 1 positive + one negative per valid position
    assert out["candidate_embed"].shape == (5, 1 + 5, EMBEDDING_DIM)
    assert model.embeddings is not None
    torch.testing.assert_close(
        out["candidate_embed"][0, 0], model.embeddings(torch.tensor(2))
    )


def test_compute_embeds_drops_padding_positives(model: RecommenderModel) -> None:
    history = torch.tensor([[1, 2, 3]])
    pos = torch.tensor([[2, 3, 0]])  # last positive is padding -> dropped
    neg = torch.tensor([[4, 5, 1]])
    type_idx = torch.tensor([[5, 4, 3]])
    with torch.no_grad():
        out = model.compute_embeds(history, type_idx, pos, neg)
    assert out["positive_mask"].tolist() == [True, True, False]
    assert out["query_embed"].shape[0] == 2
    assert out["candidate_embed"].shape[0] == 2


def test_normalized_query_embeds(
    model_config: ModelConfig, items_dataset: datasets.Dataset
) -> None:
    rec_model = RecommenderModel(
        model_config.model_copy(update={"is_normalized": True})
    )
    rec_model.configure_embeddings(items_dataset)
    idx = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        out = rec_model.compute_embeds(idx, idx, idx, idx)
    norms = out["query_embed"].norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones_like(norms))


def test_save_load_roundtrip(model: RecommenderModel, tmp_path: pathlib.Path) -> None:
    model.save(str(tmp_path))
    loaded = RecommenderModel.load(str(tmp_path))
    assert loaded.config.hidden_size == model.config.hidden_size
    assert loaded.config.num_attention_heads == model.config.num_attention_heads
    assert loaded.config.max_seq_length == model.config.max_seq_length
    assert loaded.config.pooling_mode == model.config.pooling_mode
    assert loaded.config.type_vocab_size == model.config.type_vocab_size

    item_embeds = torch.randn(1, 3, EMBEDDING_DIM)
    loaded.eval()
    with torch.no_grad():
        expected = model(item_embeds=item_embeds)["sentence_embedding"]
        # loaded model has no item embeddings configured, so call the encoder directly
        actual = loaded.model(
            {
                "inputs_embeds": item_embeds,
                "attention_mask": torch.ones(1, 3).long(),
                "token_type_ids": torch.full((1, 3), settings.default_type_id),
            }
        )["sentence_embedding"]
    torch.testing.assert_close(actual, expected)


def test_pooler_is_never_built(model: RecommenderModel, tmp_path: pathlib.Path) -> None:
    assert model.model[0].auto_model.pooler is None
    assert not any("pooler" in key for key in model.state_dict())

    model.save(str(tmp_path))
    loaded = RecommenderModel.load(str(tmp_path))
    assert loaded.model[0].auto_model.pooler is None


def test_new_model_trains_but_loaded_model_is_eval(
    model_config: ModelConfig, tmp_path: pathlib.Path
) -> None:
    fresh = RecommenderModel(model_config)
    assert all(m.training for m in fresh.modules())  # encoder dropout is active

    fresh.save(str(tmp_path))
    loaded = RecommenderModel.load(str(tmp_path))
    assert not loaded.model[0].auto_model.training  # inference mode is kept


def test_dropout_prob_is_configurable_and_survives_load(
    model_config: ModelConfig, tmp_path: pathlib.Path
) -> None:
    rec_model = RecommenderModel(model_config.model_copy(update={"dropout_prob": 0.3}))
    probs = {
        m.p
        for m in rec_model.model[0].auto_model.modules()
        if isinstance(m, torch.nn.Dropout)
    }
    assert probs == {0.3}

    rec_model.save(str(tmp_path))
    assert RecommenderModel.load(str(tmp_path)).config.dropout_prob == 0.3
