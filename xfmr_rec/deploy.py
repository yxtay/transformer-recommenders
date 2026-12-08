from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pydantic
from jsonargparse import auto_cli

from xfmr_rec.datamodule import SeqDataModule
from xfmr_rec.service import (
    EXAMPLE_ITEM,
    EXAMPLE_USER,
    ItemCandidate,
    ItemQuery,
    Service,
    UserQuery,
)
from xfmr_rec.trainer import LightningCLI, RecommenderLightningModule

if TYPE_CHECKING:
    import bentoml


def call_api(
    service: type[bentoml.Service[Any]], api_name: str, api_input: dict[str, Any]
) -> dict[str, Any]:
    """Invoke a BentoML service endpoint using a Starlette test client."""
    from starlette.testclient import TestClient

    # disable prometheus, which can cause duplicated metrics error with repeated runs
    service.config["metrics"] = {"enabled": False}

    asgi_app = service.to_asgi()
    with TestClient(asgi_app) as client:
        response = client.post(f"/{api_name}", json=api_input)
        response.raise_for_status()
        return response.json()


def smoke_test(
    service: type[bentoml.Service[Any]],
    example_item: ItemQuery = EXAMPLE_ITEM,
    example_user: UserQuery = EXAMPLE_USER,
) -> None:
    """Execute a set of sanity-check API calls against a BentoML service.

    ``example_item`` and ``example_user`` are the expected records for id ``"1"``.
    """
    import rich

    item_data = call_api(service, "item_id", {"item_id": "1"})
    item = ItemQuery.model_validate(item_data)
    rich.print(item)
    exclude_fields = {"embedding"}
    assert item.model_dump(exclude=exclude_fields) == example_item.model_dump(
        exclude=exclude_fields
    ), f"{item = } != {example_item = }"

    user_data = call_api(service, "user_id", {"user_id": "1"})
    user = UserQuery.model_validate(user_data)
    rich.print(user)
    exclude_fields = {"history", "target"}
    assert user.model_dump(exclude=exclude_fields) == example_user.model_dump(
        exclude=exclude_fields
    ), f"{user = } != {example_user = }"

    limit = 5
    item_recs = call_api(
        service, "recommend_with_item_id", {"item_id": "1", "limit": limit}
    )
    item_recs = pydantic.TypeAdapter(list[ItemCandidate]).validate_python(item_recs)
    rich.print(item_recs)
    assert len(item_recs) == limit, f"{len(item_recs) = } != {limit}"

    user_recs = call_api(
        service, "recommend_with_user_id", {"user_id": "1", "limit": limit}
    )
    user_recs = pydantic.TypeAdapter(list[ItemCandidate]).validate_python(user_recs)
    rich.print(user_recs)
    assert len(user_recs) == limit, f"{len(user_recs) = } != {limit}"


def main(ckpt_path: str = "") -> None:
    """CLI helper: prepare trainer, save model, and run basic validation."""
    cli = LightningCLI(RecommenderLightningModule, SeqDataModule, model_name="xfmr_rec")
    trainer = cli.prepare_trainer(ckpt_path=ckpt_path)
    cli.save_model(trainer=trainer)
    smoke_test(Service)


def cli_main() -> None:
    auto_cli(main, as_positional=False)


if __name__ == "__main__":
    cli_main()
