"""
Tests for the detectability analysis in ``src/validation/power_analysis.py``.

The module exists to put a number on how small a difference MARIDA's test split
could have resolved, and that number goes into the thesis as a defence of a
negative result. So the properties worth testing are the ones that would make
the number quietly wrong rather than make the module crash:

* the contrast SE must be the SD of the *paired* difference, not a combination
  of two marginal SEs -- getting this wrong inflates the MDE and overstates the
  benchmark's weakness;
* the required-sample multiplier must be the square of the MDE ratio, since SE
  goes as 1/sqrt(n) and a linear scaling would understate the requirement by an
  order of magnitude;
* the design effect must come out at 1 when there is genuinely no clustering,
  because an uncalibrated design effect would turn "381 pixels are worth 52
  independent ones" into an arbitrary figure.
"""

import numpy as np
import pytest

from src.validation.power_analysis import (Z_ALPHA, Z_POWER_80, design_effect,
                                           mde_table, observed_spread,
                                           paired_standard_errors,
                                           required_scaling, resample_metrics,
                                           scaling_curve)

N_BOOT = 400
SEED = 0


def _counts(tp, fp, fn, n_patches):
    """An (n_patches, 3) count array with the same confusion counts per patch."""
    return np.tile(np.array([tp, fp, fn]), (n_patches, 1))


def _random_counts(n_patches, rng, scale=4):
    """Per-patch counts with independent Poisson-ish variation."""
    return np.stack([rng.integers(0, scale, n_patches) + 1,
                     rng.integers(0, scale, n_patches) + 1,
                     rng.integers(0, scale, n_patches) + 1], axis=1)


def test_identical_models_have_zero_paired_se():
    """
    Two models with identical per-patch counts must contrast at SE exactly 0.

    This is the pairing test. Each model's own metric varies a lot across
    resamples, so an implementation that combined marginal SEs would report a
    large SE here; the paired difference is identically zero on every resample.
    """
    rng = np.random.default_rng(SEED)
    c = _random_counts(60, rng)
    counts = {"rf": c, "unet": c.copy()}
    dists = resample_metrics(counts, 60, N_BOOT, SEED)

    # Each model is genuinely varying ...
    assert np.std(dists["rf"]["f1"]) > 0.0
    # ... but the paired contrast is not.
    ses = paired_standard_errors(dists, ["rf", "unet"])
    for value in ses["unet_minus_rf"].values():
        assert value == pytest.approx(0.0, abs=1e-12)


def test_paired_se_is_smaller_than_unpaired_for_correlated_models():
    """
    Pairing must remove the shared difficulty component.

    Two models that differ by a constant per-patch offset share all of the
    patch-to-patch variation. The SD of their difference must therefore be well
    below the quadrature sum of their marginal SDs, which is what an unpaired
    analysis would use.
    """
    rng = np.random.default_rng(SEED)
    a = _random_counts(80, rng, scale=6)
    b = a.copy()
    b[:, 0] += 1          # one more true positive per patch
    b[:, 2] = np.maximum(b[:, 2] - 1, 0)

    dists = resample_metrics({"rf": a, "unet": b}, 80, N_BOOT, SEED)
    paired = paired_standard_errors(dists, ["rf", "unet"])["unet_minus_rf"]["f1"]
    unpaired = float(np.hypot(np.std(dists["rf"]["f1"], ddof=1),
                              np.std(dists["unet"]["f1"], ddof=1)))
    assert paired < unpaired / 2


def test_mde_uses_the_two_sided_95_and_80_power_constants():
    ses = {"unet_minus_rf": {"f1": 0.02, "iou": 0.05,
                             "precision": 0.03, "recall": 0.04}}
    table = mde_table(ses)["unet_minus_rf"]
    assert table["f1"]["mde_ci"] == pytest.approx(Z_ALPHA * 0.02)
    assert table["f1"]["mde_80"] == pytest.approx((Z_ALPHA + Z_POWER_80) * 0.02)
    # The 80%-power MDE must be the larger of the two, or the module would be
    # quoting the optimistic figure as the conservative one.
    assert table["iou"]["mde_80"] > table["iou"]["mde_ci"]


def test_required_scaling_is_quadratic_in_the_mde_ratio():
    """Halving the detectable effect must cost 4x the patches, not 2x."""
    ses = {"a_minus_b": {k: 0.01 for k in ("f1", "iou", "precision", "recall")}}
    mdes = mde_table(ses)
    spread = {k: {"spread": 0.05} for k in ("f1", "iou", "precision", "recall")}

    coarse = required_scaling(mdes, spread, {"f1": 0.04})["f1"]
    fine = required_scaling(mdes, spread, {"f1": 0.02})["f1"]
    assert fine["patches_multiplier_mean"] == pytest.approx(
        4 * coarse["patches_multiplier_mean"])

    mde = mdes["a_minus_b"]["f1"]["mde_80"]
    assert coarse["patches_multiplier_mean"] == pytest.approx((mde / 0.04) ** 2)


def test_required_scaling_falls_back_to_the_observed_spread():
    ses = {"a_minus_b": {k: 0.01 for k in ("f1", "iou", "precision", "recall")}}
    spread = {k: {"spread": 0.05} for k in ("f1", "iou", "precision", "recall")}
    out = required_scaling(mde_table(ses), spread, None)
    assert out["f1"]["target_delta"] == pytest.approx(0.05)
    # An explicit target for one metric must not leak into the others.
    out = required_scaling(mde_table(ses), spread, {"f1": 0.01})
    assert out["f1"]["target_delta"] == pytest.approx(0.01)
    assert out["iou"]["target_delta"] == pytest.approx(0.05)


def test_observed_spread_names_the_extreme_models():
    point = {"rf": {k: 0.8 for k in ("f1", "iou", "precision", "recall")},
             "unet": {k: 0.7 for k in ("f1", "iou", "precision", "recall")},
             "cnn_w16": {k: 0.75 for k in ("f1", "iou", "precision", "recall")}}
    out = observed_spread(point, ["rf", "cnn_w16", "unet"])["f1"]
    assert out["spread"] == pytest.approx(0.1)
    assert out["max_model"] == "rf" and out["min_model"] == "unet"


def test_se_scales_as_inverse_root_n():
    """
    The measured exponent must land near -0.5 on data that satisfies the model.

    The 12.9x figure quoted in the thesis is an extrapolation along this curve,
    so the fit is load-bearing. With independent per-patch counts the exponent
    is theoretically -0.5; a tolerance of 0.05 leaves room for 400 resamples of
    Monte Carlo noise without admitting a linear or quartic error.
    """
    rng = np.random.default_rng(SEED)
    counts = {"rf": _random_counts(200, rng, scale=6),
              "unet": _random_counts(200, rng, scale=6)}
    curve = scaling_curve(counts, ["rf", "unet"], N_BOOT, SEED)

    for metric, exponent in curve["fitted_exponent"].items():
        assert exponent == pytest.approx(-0.5, abs=0.05), metric
    # SE must fall monotonically as patches are added.
    f1s = [p["mean_se"]["f1"] for p in curve["points"]]
    assert all(b < a for a, b in zip(f1s, f1s[1:]))


def test_design_effect_is_one_without_clustering():
    """
    One debris pixel per patch is the unclustered case, and must give deff ~ 1.

    When each patch contributes a single annotated pixel, resampling patches IS
    resampling pixels, so the patch bootstrap and the binomial standard error
    have to agree. This is the calibration check behind the effective-sample-size
    figure: if deff came out at 3 here, the reported "381 pixels are worth 52"
    would be an artifact of the formula rather than a property of the data.
    """
    n_patches = 600
    rng = np.random.default_rng(SEED)
    # Each patch: exactly one annotated debris pixel, correct 70% of the time,
    # and one predicted positive that is a false positive 30% of the time.
    hit = rng.random(n_patches) < 0.7
    counts = {"rf": np.stack([hit.astype(int),
                              (~hit).astype(int),
                              (~hit).astype(int)], axis=1)}
    n_debris = int(counts["rf"][:, 0].sum() + counts["rf"][:, 2].sum())
    assert n_debris == n_patches

    point = {"rf": {"recall": float(hit.mean()), "precision": float(hit.mean()),
                    "f1": float(hit.mean()), "iou": float(hit.mean())}}
    dists = resample_metrics(counts, n_patches, 2000, SEED)
    deff = design_effect(counts, dists, point, ["rf"], n_debris)["rf"]["recall"]

    assert deff["denominator_pixels"] == n_patches
    assert deff["design_effect"] == pytest.approx(1.0, abs=0.15)
    assert deff["effective_sample_size"] == pytest.approx(n_patches, rel=0.2)


def test_design_effect_exceeds_one_when_pixels_cluster():
    """
    All-or-nothing patches must inflate the variance well above binomial.

    This is MARIDA's actual failure mode -- a model that finds a slick gets all
    of its pixels at once -- so the design effect has to be able to see it.
    """
    n_patches, per_patch = 200, 20
    rng = np.random.default_rng(SEED)
    hit = rng.random(n_patches) < 0.7
    counts = {"rf": np.stack([hit * per_patch,
                              (~hit) * per_patch,
                              (~hit) * per_patch], axis=1).astype(int)}
    n_debris = int(counts["rf"][:, 0].sum() + counts["rf"][:, 2].sum())
    point = {"rf": {k: float(hit.mean()) for k in
                    ("recall", "precision", "f1", "iou")}}
    dists = resample_metrics(counts, n_patches, 2000, SEED)
    deff = design_effect(counts, dists, point, ["rf"], n_debris)["rf"]["recall"]

    # Every pixel in a patch shares one coin flip, so the variance inflation
    # should be on the order of the patch size.
    assert deff["design_effect"] > 5
    assert deff["effective_sample_size"] < n_debris / 5


def test_resample_metrics_draws_more_patches_than_exist():
    """
    The scaling curve needs draws larger than the split; that must be allowed.

    Drawing 4x the patches is how the module answers "what would a bigger
    benchmark buy?", and it must widen nothing and narrow the SE.
    """
    rng = np.random.default_rng(SEED)
    counts = {"rf": _random_counts(50, rng)}
    small = resample_metrics(counts, 50, N_BOOT, SEED)
    large = resample_metrics(counts, 200, N_BOOT, SEED)
    assert np.std(large["rf"]["f1"]) < np.std(small["rf"]["f1"])
