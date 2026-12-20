"""
Tests for decision-threshold selection.

These pin the two things that are easy to get wrong and invisible once wrong:

  1. **Which row wins a tie.** On a split holding ~1,075 debris pixels, adjacent
     cuts routinely produce the identical confusion matrix, so the metric is flat
     over a run of thresholds and `max()` would silently return whichever end of
     the plateau it met first. The selected cut must be the plateau's midpoint.

  2. **That "max F1" is not a second option.** At a fixed threshold
     `F1 = 2*IoU/(1 + IoU)`, strictly increasing, so a max-F1 criterion would
     select the identical row. The identity is asserted here so that the absence
     of a `"max_f1"` choice reads as a decision rather than an omission.

The guards against misuse (a recall floor with no argued value, a floor silently
ignored, an unreachable floor) are tested too: each one is a way of appearing to
have chosen a threshold without having chosen one.
"""

import numpy as np
import pytest

from src.validation.threshold import (
    DEFAULT_THRESHOLDS,
    _plateau_pick,
    select_threshold,
    sweep_thresholds,
)


# --------------------------------------------------------------------------
# Tie-breaking: the midpoint of the plateau, not its edge
# --------------------------------------------------------------------------

def _plateau_case():
    """
    Probabilities at only 0.1 and 0.9, so every cut in (0.1, 0.9] predicts
    identically: TP 2, FP 1, FN 0 -> IoU 2/3, flat across seven candidates.
    """
    y_true = np.array([0, 0, 1, 1], dtype=np.uint8)
    y_prob = np.array([0.1, 0.9, 0.9, 0.9])
    thresholds = np.array([0.05, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.95])
    return y_true, y_prob, thresholds


def test_max_iou_returns_the_midpoint_of_a_tied_plateau():
    y_true, y_prob, thresholds = _plateau_case()

    chosen, row = select_threshold(y_true, y_prob, thresholds=thresholds)

    assert row["iou"] == pytest.approx(2 / 3)
    # Seven cuts (0.2 .. 0.8) tie. The midpoint is 0.5; the first is 0.2.
    assert chosen == pytest.approx(0.5)


def test_the_plateau_is_genuinely_flat_so_the_midpoint_is_a_real_choice():
    """Guard the fixture itself: if the tie vanished, the test above would pass
    for the wrong reason."""
    y_true, y_prob, thresholds = _plateau_case()
    rows = sweep_thresholds(y_true, y_prob, thresholds=thresholds)

    tied = [r for r in rows if r["iou"] == pytest.approx(2 / 3)]
    assert len(tied) == 7
    assert {r["tp"] for r in tied} == {2}
    assert {r["fp"] for r in tied} == {1}


def test_plateau_pick_prefers_the_longest_run_when_the_tie_is_split():
    """Neither IoU nor precision is guaranteed unimodal, so a tie can arrive in
    two separate runs. The longer one wins."""
    rows = [{"iou": v} for v in (0.5, 0.9, 0.9, 0.5, 0.9, 0.9, 0.9, 0.5)]

    pick, width = _plateau_pick(rows, "iou")

    assert width == 3           # the run at indices 4-6, not the pair at 1-2
    assert pick == 5            # its midpoint


def test_plateau_pick_breaks_a_run_length_tie_toward_lower_thresholds():
    rows = [{"iou": v} for v in (0.9, 0.9, 0.5, 0.9, 0.9)]

    pick, width = _plateau_pick(rows, "iou")

    assert width == 2
    assert pick == 0            # first of the two equal-length runs


def test_plateau_pick_handles_a_unique_maximum():
    rows = [{"iou": v} for v in (0.1, 0.4, 0.2)]
    assert _plateau_pick(rows, "iou") == (1, 1)


# --------------------------------------------------------------------------
# max_iou == max_f1, which is why only one of them is offered
# --------------------------------------------------------------------------

def test_f1_is_a_strictly_increasing_function_of_iou_at_every_cut():
    rng = np.random.default_rng(0)
    y_true = (rng.random(4000) < 0.02).astype(np.uint8)
    y_prob = np.clip(rng.random(4000) * 0.6 + y_true * 0.35, 0, 1)

    rows = sweep_thresholds(y_true, y_prob)

    for r in rows:
        if r["iou"] > 0:
            assert r["f1"] == pytest.approx(2 * r["iou"] / (1 + r["iou"]))


def test_selecting_on_f1_would_return_the_same_row_as_max_iou():
    rng = np.random.default_rng(1)
    y_true = (rng.random(4000) < 0.02).astype(np.uint8)
    y_prob = np.clip(rng.random(4000) * 0.6 + y_true * 0.35, 0, 1)

    rows = sweep_thresholds(y_true, y_prob)
    by_iou, _ = _plateau_pick(rows, "iou")
    by_f1, _ = _plateau_pick(rows, "f1")

    assert by_iou == by_f1


def test_max_iou_rejects_a_recall_floor_instead_of_ignoring_it():
    y_true, y_prob, thresholds = _plateau_case()

    with pytest.raises(ValueError, match="meaningless"):
        select_threshold(y_true, y_prob, thresholds=thresholds,
                         criterion="max_iou", min_recall=0.9)


# --------------------------------------------------------------------------
# recall_constrained
# --------------------------------------------------------------------------

def _recall_case():
    """
    Precision rises with the threshold while recall falls, so the constraint
    binds. At 0.65 precision reaches 1.0 with recall still 2/3.
    """
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8)
    y_prob = np.array([0.1, 0.2, 0.6, 0.4, 0.7, 0.9])
    thresholds = np.array([0.3, 0.5, 0.65, 0.8])
    return y_true, y_prob, thresholds


def test_recall_constrained_maximises_precision_within_the_floor():
    y_true, y_prob, thresholds = _recall_case()

    chosen, row = select_threshold(
        y_true, y_prob, thresholds=thresholds,
        criterion="recall_constrained", min_recall=0.6,
    )

    assert chosen == pytest.approx(0.65)
    assert row["precision"] == pytest.approx(1.0)
    assert row["recall"] >= 0.6


def test_recall_constrained_honours_a_tighter_floor():
    y_true, y_prob, thresholds = _recall_case()

    chosen, row = select_threshold(
        y_true, y_prob, thresholds=thresholds,
        criterion="recall_constrained", min_recall=0.9,
    )

    # Only the 0.3 cut still reaches recall >= 0.9, so precision must drop.
    assert chosen == pytest.approx(0.3)
    assert row["recall"] == pytest.approx(1.0)
    assert row["precision"] == pytest.approx(0.75)


def test_recall_constrained_requires_an_explicit_floor():
    y_true, y_prob, thresholds = _recall_case()

    with pytest.raises(ValueError, match="requires an explicit min_recall"):
        select_threshold(y_true, y_prob, thresholds=thresholds,
                         criterion="recall_constrained")


def test_an_unreachable_floor_raises_and_reports_what_is_reachable():
    y_true, y_prob, thresholds = _recall_case()

    with pytest.raises(ValueError, match="highest recall on this sweep is 1.0000"):
        select_threshold(y_true, y_prob, thresholds=thresholds,
                         criterion="recall_constrained", min_recall=1.01)


def test_recall_is_monotone_non_increasing_in_the_threshold():
    """The constraint filter assumes the admissible rows form a prefix of the
    sweep; that holds only because recall never rises with the cut."""
    rng = np.random.default_rng(2)
    y_true = (rng.random(4000) < 0.02).astype(np.uint8)
    y_prob = np.clip(rng.random(4000) * 0.6 + y_true * 0.35, 0, 1)

    recalls = [r["recall"] for r in sweep_thresholds(y_true, y_prob)]

    assert all(b <= a + 1e-12 for a, b in zip(recalls, recalls[1:]))


# --------------------------------------------------------------------------
# API contract
# --------------------------------------------------------------------------

def test_unknown_criterion_is_rejected_and_names_the_valid_ones():
    y_true, y_prob, thresholds = _plateau_case()

    with pytest.raises(ValueError, match="max_f1"):
        select_threshold(y_true, y_prob, thresholds=thresholds,
                         criterion="max_f1")


def test_the_returned_threshold_matches_the_returned_row():
    y_true, y_prob, thresholds = _plateau_case()
    chosen, row = select_threshold(y_true, y_prob, thresholds=thresholds)
    assert chosen == pytest.approx(row["threshold"])


def test_the_returned_row_is_a_copy_the_caller_may_mutate():
    y_true, y_prob, thresholds = _plateau_case()
    _, row = select_threshold(y_true, y_prob, thresholds=thresholds)
    row["iou"] = -1.0

    _, again = select_threshold(y_true, y_prob, thresholds=thresholds)
    assert again["iou"] == pytest.approx(2 / 3)


def test_selection_is_deterministic():
    rng = np.random.default_rng(3)
    y_true = (rng.random(2000) < 0.02).astype(np.uint8)
    y_prob = np.clip(rng.random(2000) * 0.6 + y_true * 0.35, 0, 1)

    first = select_threshold(y_true, y_prob)[0]
    for _ in range(3):
        assert select_threshold(y_true, y_prob)[0] == first


def test_the_default_grid_is_free_of_floating_point_drift():
    """`linspace`, not `arange`: a cut of 0.7000000000000001 silently fails the
    `>=` comparison against a probability of exactly 0.7."""
    assert len(DEFAULT_THRESHOLDS) == 99
    assert DEFAULT_THRESHOLDS[0] == pytest.approx(0.01)
    assert DEFAULT_THRESHOLDS[-1] == pytest.approx(0.99)
    assert any(t == pytest.approx(0.5, abs=1e-12) for t in DEFAULT_THRESHOLDS)
