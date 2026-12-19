"""
Tests for the target-geometry measurement in ``src/validation/target_geometry.py``.

The module's output is the thesis's mechanism claim -- debris annotations are
points, not regions, so there is no morphology for a larger receptive field to
resolve -- and the claim rests on two counts that are easy to get quietly
wrong: what ``ndimage.label`` calls one component, and what survives erosion.
Both are pinned here on masks small enough to verify by eye.

The connectivity tests matter most. At 4-connectivity a diagonal pair is two
one-pixel objects and at 8-connectivity it is one two-pixel object, and the
reported "largest component is 8 px" would change meaning with the structure
element.
"""

import numpy as np
import pytest

from src.validation.target_geometry import (context_dilution, interior_fraction,
                                            patch_components, size_distribution,
                                            window_dilution)


def _mask(rows):
    """Build a bool mask from strings of '.' and '#'."""
    return np.array([[c == "#" for c in r] for r in rows], dtype=bool)


def test_single_pixel_is_one_component_with_no_interior():
    m = _mask(["....", ".#..", "....", "...."])
    sizes, interior = patch_components(m)
    assert sizes.tolist() == [1]
    assert interior == 0


def test_solid_block_has_exactly_one_interior_pixel():
    """A 3x3 block erodes to its centre under the 4-connectivity structure."""
    m = _mask([".....", ".###.", ".###.", ".###.", "....."])
    sizes, interior = patch_components(m)
    assert sizes.tolist() == [9]
    assert interior == 1


def test_connectivity_decides_whether_a_diagonal_pair_is_one_object():
    m = _mask(["....", ".#..", "..#.", "...."])
    s4, _ = patch_components(m, connectivity=4)
    s8, _ = patch_components(m, connectivity=8)
    assert sorted(s4.tolist()) == [1, 1]
    assert s8.tolist() == [2]


def test_components_are_counted_separately_per_object():
    m = _mask(["#..#", "...#", "....", "##.."])
    sizes, interior = patch_components(m)
    assert sorted(sizes.tolist()) == [1, 2, 2]
    assert interior == 0


def test_empty_mask_yields_no_components():
    sizes, interior = patch_components(np.zeros((8, 8), dtype=bool))
    assert sizes.size == 0 and interior == 0
    assert window_dilution(np.zeros((8, 8), dtype=bool), 16).size == 0


def test_bad_connectivity_is_rejected():
    with pytest.raises(ValueError):
        patch_components(_mask(["#"]), connectivity=6)
    with pytest.raises(ValueError):
        window_dilution(_mask(["#"]), 0)


def test_no_component_smaller_than_five_can_have_an_interior():
    """
    Under 4-connectivity the smallest shape with an interior is the 5-px plus.

    This is the property that makes an edge reformulation a no-op on the test
    split, where the largest component is 8 pixels: it is not a coincidence of
    this dataset but a consequence of the shapes being small.
    """
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = rng.random((24, 24)) < 0.04
        sizes, interior = patch_components(m)
        if sizes.size and sizes.max() < 5:
            assert interior == 0


def test_window_of_one_is_all_signal():
    m = _mask(["....", ".##.", "....", "...."])
    assert window_dilution(m, 1).tolist() == [1.0, 1.0]


def test_dilution_is_the_debris_share_of_the_box():
    """A 2x2 block seen through a 16x16 window fills 4 of 256 cells."""
    m = np.zeros((64, 64), dtype=bool)
    m[30:32, 30:32] = True
    d = window_dilution(m, 16)
    assert d.size == 4
    assert np.allclose(d, 4 / 256)


def test_dilution_at_patch_size_is_the_patch_density():
    m = np.zeros((32, 32), dtype=bool)
    m[5, 5] = m[20, 20] = True
    d = window_dilution(m, 32)
    # Both pixels are far enough apart that neither box holds the other, but
    # each box is clipped at the border, so the share is at least 1/1024.
    assert d.size == 2
    assert np.all(d >= 1 / 32 ** 2)


def test_dilution_falls_as_the_square_of_the_window():
    m = np.zeros((256, 256), dtype=bool)
    m[128, 128] = True
    d16 = window_dilution(m, 16)[0]
    d32 = window_dilution(m, 32)[0]
    assert d16 == pytest.approx(1 / 256)
    assert d32 == pytest.approx(1 / 1024)
    assert d16 / d32 == pytest.approx(4.0)


def test_size_distribution_separates_its_two_denominators():
    """
    Share of components and share of pixels are different numbers.

    58% of test components are single pixels but they are only 36% of debris
    pixels; reporting one as the other is the mistake this guards.
    """
    sizes = np.array([1, 1, 1, 3, 5])        # 5 components, 11 pixels
    sd = size_distribution(sizes, n_debris=11)
    first = sd["by_size"][0]
    assert first["size"] == 1
    assert first["n_components"] == 3
    assert first["share_of_components"] == pytest.approx(3 / 5)
    assert first["cumulative_share_of_pixels"] == pytest.approx(3 / 11)
    assert sd["by_size"][-1]["cumulative_share_of_pixels"] == pytest.approx(1.0)
    assert sd["largest_component"] == 5
    assert sd["median_component"] == pytest.approx(1.0)
    assert sd["pixels_accounted_for"] == 11


def test_size_distribution_handles_a_split_with_no_debris():
    sd = size_distribution(np.zeros(0, dtype=np.int64), n_debris=0)
    assert sd["n_components"] == 0 and sd["largest_component"] == 0
    assert sd["median_component"] is None


def test_interior_fraction_arithmetic():
    r = interior_fraction(n_debris=381, n_interior=0)
    assert r["boundary_pixels"] == 381
    assert r["interior_share"] == pytest.approx(0.0)
    assert r["boundary_share"] == pytest.approx(1.0)
    r2 = interior_fraction(n_debris=100, n_interior=25)
    assert r2["boundary_pixels"] == 75
    assert r2["interior_share"] == pytest.approx(0.25)
    assert interior_fraction(0, 0)["interior_share"] is None


def test_context_dilution_reports_the_reciprocal():
    out = context_dilution({1: np.ones(4), 16: np.full(4, 1 / 128)})
    assert out["1"]["one_part_in"] == pytest.approx(1.0)
    assert out["16"]["median"] == pytest.approx(1 / 128)
    assert out["16"]["one_part_in"] == pytest.approx(128.0)
    assert out["16"]["window_area"] == 256
    assert context_dilution({32: np.zeros(0)})["32"]["median"] is None
