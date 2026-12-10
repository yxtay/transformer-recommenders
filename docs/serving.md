# Serving

`xfmr_rec/service.py` defines a BentoML service that turns a saved model into a retrieval API.

## Prerequisites

Save a model into the BentoML store first:

```bash
uv run deploy --ckpt_path <path/to/checkpoint.ckpt>
```

This validates the checkpoint (which builds the LanceDB index), stores the transformer and the index
under the `xfmr_rec` model, and smoke-tests the service. The services resolve `xfmr_rec` to the latest stored model.

## Services

- `Service`: Public API. Looks up items and users, builds the query, calls the others
- `Model`: Loads the transformer. `embed` turns a batch of item-embedding sequences into sequence embeddings
- `ItemIndex`: LanceDB `items` table: `search`, `get_id`, `get_ids`
- `UserIndex`: LanceDB `users` table: `get_id`

## Endpoints

All endpoints are `POST` with a JSON body. `limit` defaults to `top_k` (20).

- `recommend_with_item_id`: body `{"item_id": "1", "limit": 5, "exclude_ids": []}`; returns list of candidates
- `recommend_with_user_id`: body `{"user_id": "1", "limit": 5, "exclude_ids": []}`; returns list of candidates
- `recommend_with_query`: body `{"query": {"item_ids": ["1", "2"], "limit": 5}}`; returns list of candidates
- `item_id`: body `{"item_id": "1"}`; returns item text and embedding
- `user_id`: body `{"user_id": "1"}`; returns user text, history and target
- `embed_query`: body `{"query": {...}}`; returns query with its embedding filled in
- `model_version`, `model_name`: body none; returns plain-text version or name of the stored model

`exclude_ids` is optional. Items in the query are always excluded from the results.

Example response from `recommend_with_item_id` (shortened):

```json
[
  {"item_id": "3114", "item_text": "{\"title\":\"Toy Story 2 (1999)\",...}", "score": 0.83},
  {"item_id": "239", "item_text": "{\"title\":\"Goofy Movie, A (1995)\",...}", "score": 0.75}
]
```

`score` is `1 - cosine distance`. `recommend_with_query` also accepts `input_embeds` (precomputed item
embeddings) instead of `item_ids`.

## Calling the service without a server

`uv run deploy` runs the endpoints through a Starlette test client. You can do the same:

```python
from xfmr_rec.deploy import call_api
from xfmr_rec.service import Service

call_api(Service, "recommend_with_item_id", {"item_id": "1", "limit": 5})
```

## Running the server

```bash
uv run bentoml serve xfmr_rec.service:Service
curl -X POST localhost:3000/recommend_with_item_id \
  -H 'content-type: application/json' -d '{"item_id": "1", "limit": 5}'
```

Do not call one `@bentoml.api` method from another inside the same service, for example
`self.max_seq_length()` from `Model.embed`. It works in-process and through `call_api`, but over HTTP the
request never completes and the caller gets "Not able to process the request in 60.0 seconds".
Call the underlying attribute instead (`self.model.max_seq_length`).
