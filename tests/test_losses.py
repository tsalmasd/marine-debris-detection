"""
Tests for the training objective in ``src/training/train_unet.py``.

The four-variant loss experiment was cut (``NEXT_STEPS.md``, item 5 of the
order of work): the detectability analysis shows a 0.023 F1 effect cannot be
resolved on this test split, so no loss variant could produce a reportable
difference. The behaviour of the Dice term is therefore reported in the thesis
**analytically** rather than measured, which makes the derivation itself a
result -- and a derivation with nothing pinning it is the kind of claim that
quietly rots as the code moves underneath it.

So these tests exist to hold the derivation, not to guard against crashes:

* on a patch with no debris the Dice term collapses to ``S / (S + 1)``, whose
  derivative is ``1 / (S + 1)^2`` -- largest where the patch is already clean
  and negligible where the model is flooding it with false positives;
* reducing per sample and then averaging makes that collapse dominate: on the
  reference batch below, 99.1% of the Dice loss comes from the seven patches
  that contain no debris at all;
* ``pos_weight`` cannot compensate, because it scales ``target == 1`` pixels
  and an empty patch has none -- the distortion is *between* patches, not
  within one;
* masked pixels must not reach either term, or every number in Chapter 9 is
  computed over a different pixel set than it claims.

The reference values 0.7357 and 0.1991 are quoted in ``NEXT_STEPS.md`` and
restated in the thesis; they are reproduced here from the shipping code.
"""

import numpy as np
import pytest
import torch

from src.training.train_unet import masked_bce, soft_dice_loss
from src.validation.threshold import sweep_thresholds

EPS = 1.0
BIG = 20.0  # sigmoid(20) = 1 - 2e-9: "predicted" without reaching for infinity


def _bce(pos_weight=None):
    kw = {"pos_weight": torch.tensor(pos_weight)} if pos_weight else {}
    return torch.nn.BCEWithLogitsLoss(reduction="none", **kw)


def _batch(n=1, size=16):
    """Empty logits/target/valid triple, shaped as the training loop passes it."""
    return (torch.full((n, 1, size, size), -BIG),
            torch.zeros(n, size, size),
            torch.ones(n, size, size))


def _reference_batch():
    """
    The batch from ``NEXT_STEPS.md``: eight patches, one holding 100 debris
    pixels of which 90 are predicted, and seven empty ones each predicted to
    hold five.
    """
    logits, target, valid = _batch(n=8)
    flat_l, flat_t = logits.view(8, -1), target.view(8, -1)
    flat_t[0, :100] = 1.0
    flat_l[0, :90] = BIG
    for i in range(1, 8):
        flat_l[i, :5] = BIG
    return logits, target, valid


def _aggregated_dice(logits, target, valid, eps=EPS):
    """
    Dice pooled over the whole batch rather than per sample then averaged.

    Not what the model trains on; it is the comparison the thesis uses to show
    what per-sample reduction costs, so it lives here rather than in ``src``.
    """
    prob = torch.sigmoid(logits.squeeze(1)) * valid
    tgt = target * valid
    inter = (prob * tgt).sum()
    denom = prob.sum() + tgt.sum()
    return 1.0 - (2 * inter + eps) / (denom + eps)


# --------------------------------------------------------------------------- #
# Masking
# --------------------------------------------------------------------------- #
def test_invalid_pixels_cannot_change_the_dice_term():
    logits, target, valid = _batch()
    logits[0, 0, :4, :4] = BIG
    target[0, :4, :4] = 1.0
    before = soft_dice_loss(logits, target, valid)

    valid[0, 8:, :] = 0.0
    logits[0, 0, 8:, :] = BIG      # confident nonsense, all of it masked out
    target[0, 8:, :] = 1.0
    after = soft_dice_loss(logits, target, valid)

    assert after.item() == pytest.approx(before.item(), abs=1e-6)


def test_invalid_pixels_cannot_change_the_bce_term():
    criterion = _bce()
    logits, target, valid = _batch()
    logits[0, 0, :4, :4] = BIG
    target[0, :4, :4] = 1.0
    valid[0, 8:, :] = 0.0
    before = masked_bce(criterion, logits, target, valid)

    logits[0, 0, 8:, :] = BIG
    target[0, 8:, :] = 1.0
    after = masked_bce(criterion, logits, target, valid)

    assert after.item() == pytest.approx(before.item(), abs=1e-6)


def test_bce_averages_over_valid_pixels_not_all_pixels():
    """Masking half the patch must not halve the mean."""
    criterion = _bce()
    logits, target, valid = _batch()
    logits[0, 0, :, :] = 0.0       # sigmoid 0.5 everywhere, BCE = log 2
    full = masked_bce(criterion, logits, target, valid)
    valid[0, 8:, :] = 0.0
    half = masked_bce(criterion, logits, target, valid)

    assert full.item() == pytest.approx(np.log(2.0), abs=1e-6)
    assert half.item() == pytest.approx(full.item(), abs=1e-6)


# --------------------------------------------------------------------------- #
# The empty-patch collapse
# --------------------------------------------------------------------------- #
def test_empty_target_patch_is_finite_forwards_and_backwards():
    logits, target, valid = _batch()
    logits.requires_grad_(True)
    loss = soft_dice_loss(logits, target, valid)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("s", [0.0, 1.0, 5.0, 50.0])
def test_empty_patch_dice_collapses_to_s_over_s_plus_one(s):
    """With no debris in the patch, the term depends only on the mass predicted."""
    size = 16
    logits = torch.full((1, 1, size, size), -BIG)
    target = torch.zeros(1, size, size)
    valid = torch.ones(1, size, size)
    if s:                           # spread S over s pixels at probability 1
        logits.view(1, -1)[0, :int(s)] = BIG

    assert soft_dice_loss(logits, target, valid).item() == pytest.approx(
        s / (s + EPS), abs=1e-6)


@pytest.mark.parametrize("s, expected", [(0.0, 1.0), (5.0, 0.027778),
                                         (50.0, 0.000384)])
def test_empty_patch_gradient_is_largest_where_the_patch_is_cleanest(s, expected):
    """
    d/dS of S/(S+1) is 1/(S+1)^2, so the push is hardest at S = 0 and almost
    absent at S = 50. That is backwards for this task, and it is the claim the
    thesis makes in place of the cut experiment.
    """
    total = torch.tensor(s, requires_grad=True)
    (total / (total + EPS)).backward()
    assert total.grad.item() == pytest.approx(expected, rel=2e-3)


def test_pos_weight_cannot_correct_an_empty_patch():
    """
    ``pos_weight`` scales ``target == 1`` pixels only, so on a patch with no
    debris it has nothing to act on. The imbalance the Dice term introduces is
    between patches, and no per-pixel weighting reaches it.
    """
    logits, target, valid = _batch()
    logits.view(1, -1)[0, :5] = BIG
    plain = masked_bce(_bce(), logits, target, valid)
    weighted = masked_bce(_bce(pos_weight=20.0), logits, target, valid)

    assert weighted.item() == pytest.approx(plain.item(), abs=1e-6)


# --------------------------------------------------------------------------- #
# Per-sample against batch-aggregated reduction
# --------------------------------------------------------------------------- #
def test_the_two_reductions_agree_at_batch_size_one():
    logits, target, valid = _batch()
    logits.view(1, -1)[0, :40] = BIG
    target.view(1, -1)[0, :50] = 1.0

    assert soft_dice_loss(logits, target, valid).item() == pytest.approx(
        _aggregated_dice(logits, target, valid).item(), abs=1e-6)


def test_reference_batch_reproduces_the_documented_values():
    """The two numbers ``NEXT_STEPS.md`` and the thesis both quote."""
    logits, target, valid = _reference_batch()

    assert soft_dice_loss(logits, target, valid).item() == pytest.approx(
        0.7357, abs=1e-4)
    assert _aggregated_dice(logits, target, valid).item() == pytest.approx(
        0.1991, abs=1e-4)


def test_empty_patches_supply_almost_all_of_the_per_sample_dice_loss():
    """
    99.1% of the term whose docstring claims it "optimizes overlap directly"
    comes from the patches with no overlap to optimise.
    """
    logits, target, valid = _reference_batch()
    prob = torch.sigmoid(logits.squeeze(1)) * valid
    tgt = target * valid
    inter = (prob * tgt).sum(dim=(1, 2))
    denom = prob.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
    per_patch = 1.0 - (2 * inter + EPS) / (denom + EPS)

    empty_share = (per_patch[1:].sum() / per_patch.sum()).item()
    assert empty_share == pytest.approx(0.991, abs=2e-3)
    assert per_patch[0].item() < per_patch[1].item()


# --------------------------------------------------------------------------- #
# Threshold sweep
# --------------------------------------------------------------------------- #
def test_sweep_thresholds_finds_a_known_maximum_iou_cut():
    """
    Hand-built scores where 0.5 is the *only* cut separating the classes: a
    negative sits at 0.45 and a positive at 0.55, so 0.4 admits a false
    positive and 0.6 drops a true one. The optimum has to be unique, or the
    test passes on whichever row ``max`` happens to reach first.

    Thresholds are listed rather than produced by ``arange``, whose 0.7 comes
    out as 0.7000000000000001 and would silently fail a ``>=`` against a score
    of exactly 0.7.
    """
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.2, 0.45, 0.55, 0.7, 0.9])
    thresholds = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    rows = sweep_thresholds(y_true, y_prob, thresholds=thresholds)

    best = max(rows, key=lambda r: r["iou"])
    assert best["iou"] == pytest.approx(1.0)
    assert best["threshold"] == pytest.approx(0.5)
    assert best["tp"] == 3 and best["fp"] == 0 and best["fn"] == 0
    assert sum(r["iou"] == pytest.approx(1.0) for r in rows) == 1


def test_sweep_thresholds_is_monotone_in_predicted_positives():
    """A higher cut can never predict more positives."""
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 500)
    y_prob = rng.random(500)
    rows = sweep_thresholds(y_true, y_prob,
                            thresholds=np.arange(0.1, 1.0, 0.1))

    predicted = [r["tp"] + r["fp"] for r in rows]
    assert predicted == sorted(predicted, reverse=True)
