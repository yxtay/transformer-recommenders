from __future__ import annotations

from typing import Annotated, Any

import bentoml
import numpy as np
import pydantic
import torch
from bentoml.exceptions import NotFound
from bentoml.validators import DType
from loguru import logger
from sentence_transformers import SentenceTransformer
from torch.nn.utils.rnn import pad_sequence

from xfmr_rec.index import LanceIndex, LanceIndexConfig
from xfmr_rec.settings import settings

NumpyArrayType = Annotated[
    np.ndarray[tuple[int], np.dtype[np.float32]], DType("float32")
]
MODEL_NAME = "xfmr_rec"


def prefix_row(row: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Rename index columns ``id`` and ``text`` to ``{prefix}_id`` and ``{prefix}_text``."""
    return {f"{prefix}_{k}" if k in {"id", "text"} else k: v for k, v in row.items()}


class Activity(pydantic.BaseModel):
    item_id: list[str]
    item_text: list[str]


class Query(bentoml.IODescriptor):
    """Query object containing embedding and search parameters.

    Attributes:
        embedding: The computed embedding for the query.
        item_ids: List of item ids to base recommendations on.
        item_texts: List of item texts to base recommendations on.
        input_embeds: Precomputed item embeddings.
        exclude_ids: List of item ids to exclude from results.
        limit: Maximum number of results to return.
    """

    embedding: NumpyArrayType | None = None
    item_ids: list[str] | None = None
    item_texts: list[str] | None = None
    input_embeds: NumpyArrayType | None = None
    exclude_ids: list[str] | None = None
    limit: int = settings.top_k


class UserQuery(pydantic.BaseModel):
    user_id: str = "0"
    user_text: str = ""
    history: Activity | None = None
    target: Activity | None = None


class ItemQuery(bentoml.IODescriptor):
    item_id: str = "0"
    item_text: str = ""
    embedding: NumpyArrayType | None = None


class ItemCandidate(pydantic.BaseModel):
    item_id: str
    item_text: str
    score: float


def pad_input_embeds(
    queries: list[Query], max_seq_length: int, embed_dim: int
) -> torch.Tensor:
    """Right-pad each query's ``input_embeds`` (last ``max_seq_length`` rows) into a batch."""
    return pad_sequence(
        [
            torch.as_tensor(query.input_embeds[-max_seq_length:])
            if query.input_embeds is not None
            else torch.zeros(1, embed_dim)
            for query in queries
        ],
        batch_first=True,
    )


def select_item_embeds(
    item_ids: list[str], items: dict[str, ItemQuery], max_seq_length: int
) -> tuple[list[str], np.ndarray | None]:
    """Keep known ids, truncate to the last ``max_seq_length`` and stack their embeddings."""
    item_ids = [item_id for item_id in item_ids if item_id in items][-max_seq_length:]
    embeddings = [items[item_id].embedding for item_id in item_ids]
    return item_ids, np.stack(embeddings) if embeddings else None


def build_user_query(
    user: UserQuery, exclude_ids: list[str] | None, limit: int
) -> Query:
    """Build a recommendation query from a user's history followed by target items."""
    item_ids: list[str] = []
    item_texts: list[str] = []
    for activity in (user.history, user.target):
        if activity:
            item_ids += activity.item_id
            item_texts += activity.item_text
    return Query(
        item_ids=item_ids, item_texts=item_texts, exclude_ids=exclude_ids, limit=limit
    )


EXAMPLE_ITEM = ItemQuery(
    item_id="1",
    item_text='{"title":"Toy Story (1995)","genres":["Animation","Children\'s","Comedy"]}',
)

EXAMPLE_USER = UserQuery(
    user_id="1",
    user_text='{"gender":"F","age":1,"occupation":10,"zipcode":"48067"}',
)

packages = [
    "--extra-index-url https://download.pytorch.org/whl/cpu",
    "datasets",
    "lancedb",
    "loguru",
    "pylance",
    "sentence-transformers[onnx]",
    "sqlalchemy",
]
IMAGE = bentoml.images.Image().python_packages(*packages)
ENVS = [{"name": "UV_NO_CACHE", "value": "1"}]


@bentoml.service()
class Model:
    model_ref = bentoml.models.BentoModel(MODEL_NAME)

    @logger.catch(reraise=True)
    def __init__(self) -> None:
        """Load the SentenceTransformer used for sequence-embedded queries."""
        model_path = self.model_ref.path_of(settings.transformer_path)
        self.model = SentenceTransformer(
            model_path,
            # no pooler weights are saved; see xfmr_rec.models.MODEL_KWARGS
            model_kwargs={"add_pooling_layer": False},
        ).eval()
        self.embed_dim: int = self.model.get_embedding_dimension()
        logger.info("model loaded: {}", model_path)

    @bentoml.api()
    def max_seq_length(self) -> int:
        return self.model.max_seq_length

    @bentoml.api(batchable=True)
    @logger.catch(reraise=True)
    @torch.inference_mode()
    def embed(self, queries: list[Query]) -> list[Query]:
        """Embed a batch of queries using the SentenceTransformer."""
        # not self.max_seq_length(): calling a @bentoml.api method from another API
        # hangs once served over HTTP, while in-process tests and TestClient pass
        inputs_embeds = pad_input_embeds(
            queries, self.model.max_seq_length, self.embed_dim
        ).to(self.model.device)

        attention_mask = (inputs_embeds != 0).any(-1)
        embeddings = self.model(
            {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
        )["sentence_embedding"].numpy(force=True)

        for query, embedding in zip(queries, embeddings, strict=True):
            query.embedding = embedding
        return queries


@bentoml.service()
class ItemIndex:
    model_ref = bentoml.models.BentoModel(MODEL_NAME)

    @logger.catch(reraise=True)
    def __init__(self) -> None:
        """Initialize the item index dependency."""
        lance_db_path = self.model_ref.path_of(settings.lance_db_path)
        config = LanceIndexConfig(
            lancedb_path=lance_db_path, table_name=settings.items_table_name
        )
        self.index = LanceIndex.load(config)

    @bentoml.api()
    @logger.catch(reraise=True)
    def search(self, query: Query) -> list[ItemCandidate]:
        """Search for item candidates by embedding."""
        assert query.embedding is not None
        results = self.index.search(
            query.embedding,
            exclude_ids=query.exclude_ids,
            limit=query.limit,
        )
        return pydantic.TypeAdapter(list[ItemCandidate]).validate_python(
            [prefix_row(row, "item") for row in results.to_pylist()]
        )

    @bentoml.api()
    @logger.catch(reraise=True)
    def get_id(self, item_id: str) -> ItemQuery:
        result = self.index.get_ids([item_id]).to_pylist()
        if len(result) == 0:
            msg = f"item not found: {item_id = }"
            raise NotFound(msg)
        return ItemQuery.model_validate(prefix_row(result[0], "item"))

    @bentoml.api()
    @logger.catch(reraise=True)
    def get_ids(self, item_ids: list[str]) -> dict[str, ItemQuery]:
        results = self.index.get_ids(item_ids)
        results = pydantic.TypeAdapter(list[ItemQuery]).validate_python(
            [prefix_row(row, "item") for row in results.to_pylist()]
        )
        return {item.item_id: item for item in results}


@bentoml.service()
class UserIndex:
    model_ref = bentoml.models.BentoModel(MODEL_NAME)

    @logger.catch(reraise=True)
    def __init__(self) -> None:
        """Initialize the user index dependency."""
        lance_db_path = self.model_ref.path_of(settings.lance_db_path)
        config = LanceIndexConfig(
            lancedb_path=lance_db_path, table_name=settings.users_table_name
        )
        self.index = LanceIndex.load(config)

    @bentoml.api()
    @logger.catch(reraise=True)
    def get_id(self, user_id: str) -> UserQuery:
        result = self.index.get_ids([user_id]).to_pylist()
        if len(result) == 0:
            msg = f"user not found: {user_id = }"
            raise NotFound(msg)
        return UserQuery.model_validate(prefix_row(result[0], "user"))


@bentoml.service(image=IMAGE, envs=ENVS, workers="cpu_count")
class Service:
    model_ref = bentoml.models.BentoModel(MODEL_NAME)
    model = bentoml.depends(Model)
    item_index = bentoml.depends(ItemIndex)
    user_index = bentoml.depends(UserIndex)

    @bentoml.api()
    @logger.catch(reraise=True)
    async def recommend_with_query(self, query: Query) -> list[ItemCandidate]:
        query = await self.process_query(query)
        query = await self.embed_query(query)
        query.exclude_ids = [
            *(query.exclude_ids or []),
            *(query.item_ids or []),
        ]
        if query.embedding is None:
            return []
        return await self.item_index.to_async.search(query)

    async def process_query(self, query: Query) -> Query:
        if query.item_ids is None:
            return query
        if query.input_embeds is not None:
            return query

        items: dict[str, ItemQuery] = await self.item_index.to_async.get_ids(
            query.item_ids
        )
        query.item_ids, query.input_embeds = select_item_embeds(
            query.item_ids, items, await self.model.to_async.max_seq_length()
        )
        return query

    @bentoml.api()
    @logger.catch(reraise=True)
    async def embed_query(self, query: Query) -> Query:
        if query.input_embeds is None:
            return query
        if query.embedding is not None:
            return query

        return (await self.model.to_async.embed([query]))[0]

    @bentoml.api()
    @logger.catch(reraise=True)
    async def recommend_with_item_id(
        self,
        item_id: str,
        exclude_ids: list[str] | None = None,
        limit: int = settings.top_k,
    ) -> list[ItemCandidate]:
        item = await self.item_id(item_id)
        query = Query(
            item_ids=[item.item_id],
            item_texts=[item.item_text],
            input_embeds=item.embedding[None, :]
            if item.embedding is not None
            else None,
            exclude_ids=exclude_ids,
            limit=limit,
        )
        return await self.recommend_with_query(query)

    @bentoml.api()
    @logger.catch(reraise=True)
    async def recommend_with_user_id(
        self,
        user_id: str,
        exclude_ids: list[str] | None = None,
        limit: int = settings.top_k,
    ) -> list[ItemCandidate]:
        user = await self.user_id(user_id)
        query = build_user_query(user, exclude_ids, limit)
        return await self.recommend_with_query(query)

    @bentoml.api()
    @logger.catch(reraise=True)
    async def item_id(self, item_id: str) -> ItemQuery:
        return await self.item_index.to_async.get_id(item_id)

    @bentoml.api()
    @logger.catch(reraise=True)
    async def user_id(self, user_id: str) -> UserQuery:
        return await self.user_index.to_async.get_id(user_id)

    @bentoml.api()
    @logger.catch(reraise=True)
    async def model_version(self) -> str:
        return self.model_ref.tag.version

    @bentoml.api()
    @logger.catch(reraise=True)
    async def model_name(self) -> str:
        return self.model_ref.tag.name
