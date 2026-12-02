"""
Tests for the error breakdown in ``src/validation/error_analysis.py``.

The module's conclusions are all ratios over small subsets of 194,863 pixels --
a 49-pixel class owning a fifth of a model's false-positive budget, error sets
that turn out to be mostly disjoint -- so an off-by-one in a denominator or a
mask would change the thesis's mechanism claim without changing anything
visible. These tests pin the arithmetic on tables small enough to check by hand.

The independence baseline in :func:`error_overlap` gets particular attention:
the observed Jaccard indices are small in absolute terms (0.11-0.36) but
hundreds of times what independent models would give, and both halves of that
sentence come from this one formula.
"""

import numpy as np
import pytest

from src.validation.error_analysis import (error_overlap,
                                           false_positives_by_class,
                                           per_scene, recall_by_slick_size,
                                           worst_patches)

MODELS = ["rf", "unet"]


def _table(true_class, preds, patch_index=None):
    """Build a pixel table from plain lists."""
    true_class = np.asarray(true_class, dtype=np.uint8)
    out = {"true_class": true_class,
           "patch_index": np.asarray(
               patch_index if patch_index is not None
               else np.zeros(len(true_class)), dtype=np.int32)}
    for name, p in preds.items():
        out[f"pred_{name}"] = np.asarray(p, dtype=bool)
    return out


def test_false_positive_rate_and_share_use_different_denominators():
    """
    The rate divides by the class; the share divides by the model's total FP.

    This is the distinction the thesis rests on: Natural Organic Material has a
    49% false-positive *rate* on 49 pixels but a 21% *share* of the budget, and
    swapping the denominators would turn a real finding into a wrong one.
    """
    # 2 debris, 4 of class 4 (2 called debris), 10 of class 7 (1 called debris).
    cls = [1, 1] + [4] * 4 + [7] * 10
    rf = [True, True] + [True, True, False, False] + [True] + [False] * 9
    res = false_positives_by_class(_table(cls, {"rf": rf}), ["rf"])

    assert res["total_false_positives"]["rf"] == 3
    assert res["class_pixel_counts"][4] == 4
    assert res["by_model"]["rf"][4]["rate"] == pytest.approx(2 / 4)
    assert res["by_model"]["rf"][4]["share_of_model_fp"] == pytest.approx(2 / 3)
    assert res["by_model"]["rf"][7]["rate"] == pytest.approx(1 / 10)
    assert res["by_model"]["rf"][7]["share_of_model_fp"] == pytest.approx(1 / 3)
    # The positive class is never its own false positive.
    assert 1 not in res["by_model"]["rf"]


def test_false_positive_shares_sum_to_one():
    rng = np.random.default_rng(0)
    cls = rng.choice([1, 4, 7, 9, 12], size=400)
    preds = {"rf": rng.random(400) < 0.3, "unet": rng.random(400) < 0.2}
    res = false_positives_by_class(_table(cls, preds), MODELS)
    for m in MODELS:
        total = sum(v["share_of_model_fp"] for v in res["by_model"][m].values())
        assert total == pytest.approx(1.0)


def test_recall_by_slick_size_bins_on_the_patch_not_the_pixel():
    """
    A pixel's bin comes from how much debris its *patch* holds.

    Getting this wrong -- binning on anything per-pixel -- would put every
    debris pixel in the 1-5 bucket and silently erase the comparison.
    """
    # Patch 0: 3 debris pixels (bin 1-5). Patch 1: 8 debris (bin 6-20).
    cls = [1, 1, 1, 7] + [1] * 8
    patch = [0, 0, 0, 0] + [1] * 8
    # rf finds all of patch 0 and none of patch 1.
    rf = [True, True, True, False] + [False] * 8
    res = recall_by_slick_size(_table(cls, {"rf": rf}, patch), ["rf"])

    assert res["1-5"]["debris_pixels"] == 3
    assert res["1-5"]["patches"] == 1
    assert res["1-5"]["rf"]["recall"] == pytest.approx(1.0)
    assert res["6-20"]["debris_pixels"] == 8
    assert res["6-20"]["rf"]["recall"] == pytest.approx(0.0)
    assert res["51+"]["debris_pixels"] == 0
    assert res["51+"]["rf"]["recall"] is None


def test_identical_models_overlap_completely():
    rng = np.random.default_rng(0)
    cls = rng.choice([1, 7, 12], size=300)
    p = rng.random(300) < 0.4
    res = error_overlap(_table(cls, {"rf": p, "unet": p.copy()}), MODELS)
    for kind in ("fp", "fn"):
        d = res["pairwise"]["rf|unet"][kind]
        assert d["jaccard"] == pytest.approx(1.0)
        assert d["n_both"] == d["n_a"] == d["n_b"]
        assert res["shared_by_all"][kind]["fraction_of_union"] == pytest.approx(1.0)


def test_disjoint_error_sets_give_zero_jaccard():
    # Eight negatives; rf is wrong on the first four, unet on the last four.
    cls = [7] * 8
    rf = [True] * 4 + [False] * 4
    unet = [False] * 4 + [True] * 4
    res = error_overlap(_table(cls, {"rf": rf, "unet": unet}), MODELS)
    d = res["pairwise"]["rf|unet"]["fp"]
    assert d["jaccard"] == pytest.approx(0.0)
    assert d["n_both"] == 0
    assert res["shared_by_all"]["fp"]["n_all_models"] == 0
    assert res["shared_by_all"]["fp"]["n_any_model"] == 8


def test_independence_baseline_matches_the_closed_form():
    """
    J_indep must be pq/(p+q-pq) for marginal error rates p and q.

    The coupling factor quoted in the thesis is observed/independent, so a wrong
    baseline would scale every reported factor.
    """
    rng = np.random.default_rng(1)
    n = 20_000
    cls = np.full(n, 7, dtype=np.uint8)
    p, q = 0.10, 0.25
    rf = rng.random(n) < p
    unet = rng.random(n) < q           # genuinely independent of rf
    res = error_overlap(_table(cls, {"rf": rf, "unet": unet}), MODELS)
    d = res["pairwise"]["rf|unet"]["fp"]

    expected = (p * q) / (p + q - p * q)
    assert d["jaccard_if_independent"] == pytest.approx(expected, rel=0.05)
    # Independent draws must land near a coupling factor of 1.
    assert d["coupling_factor"] == pytest.approx(1.0, abs=0.1)


def test_overlap_separates_false_positives_from_misses():
    """A pixel can only be an FP or an FN, never both, and never nodata."""
    cls = [1, 1, 7, 7, 0]
    rf = [True, False, True, False, True]
    res = error_overlap(_table(cls, {"rf": rf, "unet": rf}), MODELS)
    # One miss (debris predicted negative) and one FP (negative predicted debris).
    assert res["shared_by_all"]["fn"]["n_any_model"] == 1
    assert res["shared_by_all"]["fp"]["n_any_model"] == 1


def test_per_scene_strips_only_the_crop_index():
    cls = [1, 1, 7, 1]
    patch = [0, 1, 1, 2]
    rf = [True, False, True, True]
    ids = ["1-12-19_48MYU_0", "1-12-19_48MYU_7", "4-3-18_50LLR_15"]
    res = per_scene(_table(cls, {"rf": rf}, patch), ids, ["rf"])

    assert set(res) == {"1-12-19_48MYU", "4-3-18_50LLR"}
    first = res["1-12-19_48MYU"]
    assert first["patches"] == 2 and first["pixels"] == 3
    assert first["debris_pixels"] == 2
    # tp=1, fp=1, fn=1 -> F1 = 2/(2+1+1) = 0.5
    assert first["rf"]["f1"] == pytest.approx(0.5)
    assert res["4-3-18_50LLR"]["rf"]["recall"] == pytest.approx(1.0)


def test_worst_patches_ranks_on_the_total_over_models():
    cls = [7, 7, 1, 1]
    patch = [0, 1, 1, 2]
    # Patch 1 collects an FP from both models plus a miss; patch 0 one FP.
    rf = [True, True, False, True]
    unet = [False, True, False, True]
    res = worst_patches(_table(cls, {"rf": rf, "unet": unet}, patch),
                        ["p0", "p1", "p2"], MODELS, top=5)

    assert res["most_false_positives"][0]["patch_id"] == "p1"
    assert res["most_false_positives"][0]["total_over_models"] == 2
    assert res["most_misses"][0]["patch_id"] == "p1"
    # Patches with no errors of that kind are omitted rather than listed at 0.
    assert all(r["total_over_models"] > 0 for r in res["most_misses"])
    assert "p2" not in [r["patch_id"] for r in res["most_misses"]]
