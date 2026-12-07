from __future__ import annotations

import pytest
import torch

from xfmr_rec.metrics import METRIC_FNS, compute_retrieval_metrics

METRIC_NAMES = [fn.__name__ for fn in METRIC_FNS]


def test_empty_targets_return_empty_dict() -> None:
    assert compute_retrieval_metrics(["a", "b"], set(), top_k=2) == {}
    assert compute_retrieval_metrics(["a", "b"], [], top_k=2) == {}


def test_returns_scalar_tensor_per_metric() -> None:
    metrics = compute_retrieval_metrics(["a", "b", "c"], {"b"}, top_k=3)
    assert list(metrics) == METRIC_NAMES
    for value in metrics.values():
        assert isinstance(value, torch.Tensor)
        assert value.dim() == 0


def test_perfect_ranking() -> None:
    metrics = compute_retrieval_metrics(["a", "b", "c"], {"a"}, top_k=3)
    expected = {
        "retrieval_normalized_dcg": 1.0,
        "retrieval_average_precision": 1.0,
        "retrieval_auroc": 1.0,
        "retrieval_precision": 1 / 3,
        "retrieval_recall": 1.0,
        "retrieval_hit_rate": 1.0,
        "retrieval_reciprocal_rank": 1.0,
    }
    for name, value in expected.items():
        assert metrics[name].item() == pytest.approx(value), name


def test_target_outside_top_k() -> None:
    # items = [a, b, c, d, x]; one of two relevant items (b) is in the top 2
    metrics = compute_retrieval_metrics(["a", "b", "c", "d"], ["b", "x"], top_k=2)
    expected = {
        # dcg = 1 / log2(3), ideal dcg = 1 + 1 / log2(3)
        "retrieval_normalized_dcg": (1 / 1.5849625) / (1 + 1 / 1.5849625),
        "retrieval_average_precision": 0.5,
        "retrieval_precision": 0.5,
        "retrieval_recall": 0.5,
        "retrieval_hit_rate": 1.0,
        "retrieval_reciprocal_rank": 0.5,
    }
    for name, value in expected.items():
        assert metrics[name].item() == pytest.approx(value, abs=1e-4), name


def test_missed_target_appended_after_recommendations() -> None:
    # target is absent from rec_ids so it is ranked last: no hit in top 2
    metrics = compute_retrieval_metrics(["a", "b", "c"], {"z"}, top_k=2)
    for name in (
        "retrieval_precision",
        "retrieval_recall",
        "retrieval_hit_rate",
        "retrieval_reciprocal_rank",
        "retrieval_average_precision",
        "retrieval_normalized_dcg",
    ):
        assert metrics[name].item() == 0.0, name


def test_fewer_recommendations_than_top_k_are_padded() -> None:
    # rec_ids padded to length 5 -> precision@5 = 1/5, target at rank 3
    metrics = compute_retrieval_metrics(["a", "b", "c"], {"c"}, top_k=5)
    assert metrics["retrieval_precision"].item() == pytest.approx(0.2)
    assert metrics["retrieval_recall"].item() == pytest.approx(1.0)
    assert metrics["retrieval_reciprocal_rank"].item() == pytest.approx(1 / 3)
    assert metrics["retrieval_average_precision"].item() == pytest.approx(1 / 3)
    assert metrics["retrieval_normalized_dcg"].item() == pytest.approx(0.5)


@pytest.mark.xfail(
    strict=True,
    reason="padding uses `+=` on the caller's list, mutating rec_ids in place",
)
def test_rec_ids_not_mutated() -> None:
    rec_ids = ["a", "b", "c"]
    compute_retrieval_metrics(rec_ids, {"c"}, top_k=5)
    assert rec_ids == ["a", "b", "c"]
