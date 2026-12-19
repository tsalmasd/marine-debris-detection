"""
Tests for the PCA compression ablation in ``src/validation/pca_ablation.py``.

The module's headline is a comparison of two percentages over the same
projection -- 99.6% of the variance retained, 5% of the FDI direction -- so the
geometry has to be right or the finding inverts. :func:`direction_retention` is
pinned against cases whose answer is known exactly (a direction inside the span,
a direction orthogonal to it), and :func:`fdi_direction` is checked against the
repository's own ``compute_fdi`` rather than against the algebra restated here,
which would only confirm that the coefficients match themselves.

``test_full_rank_rotation_is_free_for_a_linear_model`` is the pipeline check
that the Random Forest cannot provide: trees split on axis-aligned thresholds
and lose F1 to a rotation that discards nothing, so only a linear model can
confirm the projection is lossless.
"""

import numpy as np
import pytest

from src.data.dataset_loader import RF_BANDS
from src.features.spectral_indices import compute_fdi, compute_ndvi
from src.validation.pca_ablation import (build_features, direction_retention,
                                         fdi_direction, fit_pca, ndvi_feature,
                                         project)


def _bands(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((n, len(RF_BANDS))) * 0.3 + 0.02


def test_fdi_coefficients_sum_to_zero():
    """
    FDI is a contrast, so uniform brightness cancels.

    This is the algebraic reason it is near-orthogonal to PC1, which carries
    95.8% of the variance and is essentially brightness.
    """
    w = fdi_direction()
    assert w.sum() == pytest.approx(0.0, abs=1e-12)
    offset = _bands() + 0.05            # add the same reflectance to every band
    assert np.allclose(offset @ w, _bands() @ w)


def test_fdi_direction_reproduces_the_repositorys_own_index():
    """The coefficient vector must agree with ``compute_fdi``, not with itself."""
    X = _bands()
    i = {b: j for j, b in enumerate(RF_BANDS)}
    expected = compute_fdi(nir=X[:, i["B08"]], re2=X[:, i["B06"]],
                           swir1=X[:, i["B11"]])
    assert np.allclose(X @ fdi_direction(), expected, atol=1e-6)


def test_ndvi_feature_reproduces_the_repositorys_own_index():
    X = _bands()
    i = {b: j for j, b in enumerate(RF_BANDS)}
    expected = compute_ndvi(nir=X[:, i["B08"]], red=X[:, i["B04"]])
    assert np.allclose(ndvi_feature(X), expected, atol=1e-6)


def test_fdi_direction_needs_the_red_edge():
    """Without B06 there is no FDI at all -- a core claim of the thesis."""
    with pytest.raises(ValueError, match="B06"):
        fdi_direction(["B02", "B03", "B04", "B08", "B11", "B12"])


def test_components_are_ordered_by_descending_variance():
    pca = fit_pca(_bands())
    evr = pca["explained_variance_ratio"]
    assert np.all(np.diff(evr) <= 1e-12)
    assert evr.sum() == pytest.approx(1.0)
    assert (evr >= 0).all()


def test_pca_finds_a_planted_dominant_axis():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 0.01, (2000, 7))
    X[:, 2] += rng.normal(0, 5.0, 2000)          # band 2 dominates the variance
    pca = fit_pca(X)
    assert pca["explained_variance_ratio"][0] > 0.99
    assert abs(pca["components"][2, 0]) == pytest.approx(1.0, abs=1e-3)


def test_retention_is_one_inside_the_span_and_zero_outside():
    pca = fit_pca(_bands())
    V = pca["components"]
    assert direction_retention(V[:, 0], pca, 3)["retained_fraction"] == \
        pytest.approx(1.0)
    assert direction_retention(V[:, 1] + V[:, 2], pca, 3)["retained_fraction"] == \
        pytest.approx(1.0)
    # PC5 is orthogonal to the span of PC1-PC3.
    assert direction_retention(V[:, 4], pca, 3)["retained_fraction"] == \
        pytest.approx(0.0, abs=1e-12)


def test_retention_rises_monotonically_with_components_kept():
    pca = fit_pca(_bands())
    w = fdi_direction()
    r = [direction_retention(w, pca, k)["retained_fraction"] for k in range(1, 8)]
    assert np.all(np.diff(r) >= -1e-12)
    assert r[-1] == pytest.approx(1.0)      # the full basis spans everything


def test_retention_reports_variance_and_direction_separately():
    """
    The two numbers the finding contrasts must come from different places.

    A projection can retain nearly all the variance and almost none of a given
    direction; collapsing these into one field would erase the result.
    """
    pca = fit_pca(_bands())
    r = direction_retention(fdi_direction(), pca, 3)
    assert r["variance_retained"] == pytest.approx(
        pca["explained_variance_ratio"][:3].sum())
    assert r["retained_fraction"] != pytest.approx(r["variance_retained"])
    assert len(r["per_component"]) == 7
    assert r["per_component"][0]["component"] == 1


def test_zero_direction_is_rejected():
    with pytest.raises(ValueError):
        direction_retention(np.zeros(7), fit_pca(_bands()), 3)


def test_full_rank_projection_preserves_distances():
    """A full-rank PCA is a rotation about the mean, so geometry is untouched."""
    X = _bands()
    Z = project(X, fit_pca(X), X.shape[1])
    for a, b in ((0, 1), (5, 99), (12, 300)):
        assert np.linalg.norm(Z[a] - Z[b]) == pytest.approx(
            np.linalg.norm(X[a] - X[b]))


def test_full_rank_rotation_is_free_for_a_linear_model():
    """
    The pipeline check the Random Forest cannot give.

    Rotating the inputs discards no information, so a linear model must score a
    full-rank projection exactly as it scores the raw bands. The forest loses
    0.020 F1 to the same rotation because its splits are axis-aligned -- that is
    a property of trees, not a bug in the projection, and this test is what
    distinguishes the two.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(2)
    X = _bands(n=3000, seed=3)
    y = (X @ fdi_direction() + rng.normal(0, 0.01, 3000)) > 0.02
    Z = project(X, fit_pca(X), X.shape[1])

    def auc(M):
        lr = LogisticRegression(max_iter=5000).fit(M, y)
        return roc_auc_score(y, lr.decision_function(M))

    assert auc(X) == pytest.approx(auc(Z), abs=1e-4)


def test_build_features_assembles_the_advertised_columns():
    X = _bands()
    pca = fit_pca(X)
    widths = {"bands": 7, "pca": 3, "pca+fdi": 4, "pca+ndvi": 4,
              "pca+fdi+ndvi": 5, "pca_full": 7}
    for kind, w in widths.items():
        assert build_features(X, pca, kind, 3).shape == (len(X), w)
    # The FDI column is the index itself, not a rescaling of it.
    f = build_features(X, pca, "pca+fdi", 3)[:, 3]
    assert np.allclose(f, X @ fdi_direction())
    # k is honoured.
    assert build_features(X, pca, "pca+fdi", 5).shape == (len(X), 6)


def test_build_features_rejects_unknown_names():
    pca = fit_pca(_bands())
    with pytest.raises(ValueError, match="feature set"):
        build_features(_bands(), pca, "resnet", 3)
    with pytest.raises(ValueError, match="extra channel"):
        build_features(_bands(), pca, "pca+glcm", 3)
