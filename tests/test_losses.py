from __future__ import annotations

import math

import pytest
import torch

from xfmr_rec.losses import (
    LOSS_CLASSES,
    AlignmentContrastiveLoss,
    AlignmentLoss,
    ContrastiveLoss,
    EmbedLoss,
    InfoNCELoss,
    LogitsStatistics,
    LossConfig,
    NCELoss,
    PairwiseHingeLoss,
    PairwiseLogisticLoss,
    cosine_similarity_matrix,
    dot_product_matrix,
    squared_distance_matrix,
    weighted_mean,
)


def softplus(x: float) -> float:
    return math.log1p(math.exp(x))


def unit_case() -> tuple[torch.Tensor, torch.Tensor]:
    """One query, three unit-norm candidates: dot == cosine == [1, 0.6, 0]."""
    query = torch.tensor([[1.0, 0.0]])
    candidates = torch.tensor([[[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]])
    return query, candidates


# expected values for unit_case with default config (margin=0.5, scale=1.0),
# first candidate is the positive and both others are valid negatives
EXPECTED_UNIT_LOSS: dict[type[EmbedLoss], float] = {
    AlignmentLoss: 0.0,
    # contrastive: mean(relu([0.6, 0] - 0.5)) = 0.05
    ContrastiveLoss: 0.05,
    AlignmentContrastiveLoss: 0.05,
    InfoNCELoss: -math.log(math.e / (math.e + math.exp(0.6) + 1.0)),
    NCELoss: softplus(-1.0) + (softplus(0.6) + softplus(0.0)) / 2,
    # scores = logits - 1 * (1 - margin) = [0.1, -0.5] on negatives
    PairwiseHingeLoss: 0.05,
    PairwiseLogisticLoss: (softplus(0.1) + softplus(-0.5)) / 2,
}


def test_squared_distance_matrix() -> None:
    query = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    candidates = torch.tensor([[3.0, 4.0], [1.0, 0.0]])
    expected = torch.tensor([[12.5, 0.5], [6.5, 0.5]])
    torch.testing.assert_close(squared_distance_matrix(query, candidates), expected)


@pytest.mark.xfail(
    strict=True,
    reason="docstring promises (batch, num_candidates) for 3-D candidates, "
    "but torch.cdist broadcasts to (batch, batch, num_candidates)",
)
def test_squared_distance_matrix_batched_candidates_shape() -> None:
    query = torch.randn(2, 3)
    candidates = torch.randn(2, 4, 3)
    assert squared_distance_matrix(query, candidates).shape == (2, 4)


def test_dot_product_matrix() -> None:
    query = torch.tensor([[1.0, 2.0], [0.0, -1.0]])
    candidates = torch.tensor([[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]])
    expected = torch.tensor([[3.0, 2.0, 6.0], [-1.0, 0.0, -3.0]])
    torch.testing.assert_close(dot_product_matrix(query, candidates), expected)


def test_cosine_similarity_matrix() -> None:
    query = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    candidates = torch.tensor([[3.0, 0.0], [0.0, -1.0], [1.0, 1.0]])
    root_half = math.sqrt(0.5)
    expected = torch.tensor([[1.0, 0.0, root_half], [0.0, -1.0, root_half]])
    torch.testing.assert_close(
        cosine_similarity_matrix(query, candidates), expected, atol=1e-6, rtol=0
    )


def test_weighted_mean() -> None:
    values = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    weights = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 3.0]])

    row_mean = weighted_mean(values, weights, dim=1)
    torch.testing.assert_close(row_mean, torch.tensor([2.0, 5.75]))
    assert weighted_mean(values, weights, dim=1, keepdim=True).shape == (2, 1)

    # dim=None reduces over every element: (1 + 3 + 5 + 18) / 6
    torch.testing.assert_close(weighted_mean(values, weights), torch.tensor(27 / 6))


def test_weighted_mean_all_zero_weights_is_zero() -> None:
    result = weighted_mean(torch.ones(2, 3), torch.zeros(2, 3), dim=1)
    torch.testing.assert_close(result, torch.zeros(2))


def test_loss_config_defaults() -> None:
    config = LossConfig()
    assert config.target_position == "first"
    assert config.mask_false_negatives is True
    assert config.num_hard_negatives == 0
    assert config.scale == 1.0
    assert config.margin == 0.5


def test_loss_classes_registry() -> None:
    assert LogitsStatistics not in LOSS_CLASSES
    assert set(EXPECTED_UNIT_LOSS) == set(LOSS_CLASSES)


@pytest.mark.parametrize("loss_cls", LOSS_CLASSES)
def test_loss_hand_computed_value(loss_cls: type[EmbedLoss]) -> None:
    query, candidates = unit_case()
    result = loss_cls(LossConfig())(query, candidates)
    torch.testing.assert_close(
        result, torch.tensor(EXPECTED_UNIT_LOSS[loss_cls]), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("loss_cls", LOSS_CLASSES)
@pytest.mark.parametrize(
    "config",
    [
        LossConfig(margin=2.0),
        LossConfig(margin=2.0, mask_false_negatives=False),
        LossConfig(margin=2.0, target_position="diagonal", num_hard_negatives=2),
    ],
    ids=["first", "no_fn_mask", "diagonal_hard_negatives"],
)
def test_loss_is_finite_scalar_and_backpropagates(
    loss_cls: type[EmbedLoss], config: LossConfig
) -> None:
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(4, 3, generator=generator, requires_grad=True)
    candidates = torch.randn(4, 5, 3, generator=generator, requires_grad=True)

    result = loss_cls(config)(query, candidates)
    assert isinstance(result, torch.Tensor)
    assert result.dim() == 0
    assert torch.isfinite(result)

    result.backward()
    for tensor in (query, candidates):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0


def test_forward_with_explicit_target() -> None:
    query, candidates = unit_case()
    loss = AlignmentLoss(LossConfig(target_position=None))
    # positive is candidate 1 with cosine 0.6 -> 1 - 0.6
    result = loss(query, candidates, torch.tensor([1]))
    torch.testing.assert_close(result, torch.tensor(0.4))


def test_target_and_target_position_are_mutually_exclusive() -> None:
    query, candidates = unit_case()
    with pytest.raises(AssertionError):
        AlignmentLoss(LossConfig())(query, candidates, torch.tensor([0]))
    with pytest.raises(AssertionError):
        AlignmentLoss(LossConfig(target_position=None))(query, candidates)


def test_check_embeds_rejects_bad_shapes() -> None:
    loss = AlignmentLoss(LossConfig())
    with pytest.raises(AssertionError):
        loss(torch.zeros(2, 3, 1), torch.zeros(2, 4, 3))
    with pytest.raises(AssertionError):
        loss(torch.zeros(2, 3), torch.zeros(2, 3))
    with pytest.raises(AssertionError):
        loss(torch.zeros(2, 3), torch.zeros(3, 4, 3))
    with pytest.raises(AssertionError):
        loss(torch.zeros(2, 3), torch.zeros(2, 4, 5))


def test_check_target_diagonal() -> None:
    loss = AlignmentLoss(LossConfig(target_position="diagonal"))
    target = loss.check_target(torch.zeros(3, 4), None)
    assert target.tolist() == [[0], [1], [2]]


def test_mask_false_negatives() -> None:
    logits = torch.tensor([[1.0, 2.0, 0.5, 1.0]])
    target = torch.tensor([[0]])

    masked = AlignmentLoss(LossConfig(mask_false_negatives=True))
    # candidates with logit >= positive logit (including the positive) are dropped
    assert masked.mask_false_negatives(logits, target).tolist() == [
        [False, False, True, False]
    ]

    unmasked = AlignmentLoss(LossConfig(mask_false_negatives=False))
    assert unmasked.mask_false_negatives(logits, target).tolist() == [
        [False, True, True, True]
    ]


def test_mine_hard_negatives() -> None:
    logits = torch.tensor([[9.0, 0.1, 0.4, 0.3, 0.2]])
    negative_masks = torch.tensor([[False, True, True, True, True]])

    def mine(num_hard_negatives: int) -> list[list[bool]]:
        loss = AlignmentLoss(LossConfig(num_hard_negatives=num_hard_negatives))
        return loss.mine_hard_negatives(logits, negative_masks.clone()).tolist()

    assert mine(0) == negative_masks.tolist()
    assert mine(10) == negative_masks.tolist()
    assert mine(2) == [[False, False, True, True, False]]


def test_logits_statistics() -> None:
    query, candidates = unit_case()
    stats = LogitsStatistics(LossConfig())(query, candidates)
    assert isinstance(stats, dict)
    assert stats["logits/pos/mean"] == pytest.approx(1.0)
    assert stats["logits/neg/mean"] == pytest.approx(0.3)
    assert stats["logits/neg/min"] == pytest.approx(0.0)
    assert stats["logits/neg/max"] == pytest.approx(0.6)
    # both of the 2 possible negatives are valid
    assert stats["logits/neg/density"] == pytest.approx(1.0)
