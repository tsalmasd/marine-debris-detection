"""
How large is a marine-debris target, and what is left for spatial context to see?

``error_analysis.py`` establishes *that* the four models redistribute their
errors instead of removing them as the receptive field grows. It does not say
why context has so little to offer. This module measures the targets themselves.

The finding is that a MARIDA debris annotation is not a region. On the test
split the largest 4-connected component is 8 pixels, 36% of debris pixels are
isolated singletons, and **no debris pixel has four debris neighbours** -- erode
the mask by one pixel and nothing survives. The task is therefore rare-point
detection presented through a segmentation interface, and three consequences
follow directly:

* **There is no morphology to learn.** A one-pixel object has no texture, no
  boundary curvature, no elongation and no scale. A larger receptive field
  cannot resolve properties of the object, only of its surroundings -- which is
  exactly the behaviour ``error_analysis.py`` observes, where added context
  fixes the Random Forest's Ship and Wakes confusions and loses the gain again
  on Mixed Water.
* **An edge or boundary reformulation is a no-op.** Boundary-aware losses and
  edge-prediction heads differ from plain segmentation only where an object has
  an interior to exclude. Here the interior is empty, so the edge map and the
  class mask are the same array.
* **Region-pooling architectures dilute the signal.** :func:`context_dilution`
  reports what fraction of a w x w receptive field the target actually occupies.
  Anything that averages features over a region -- superpixel graphs, patch
  embeddings, stride-4 feature pyramids -- pays that ratio directly.

``size_distribution`` is reported per connected component, which is *not* the
quantity ``error_analysis.recall_by_slick_size`` bins on: that one bins on
debris pixels per patch. A patch holding 24 debris pixels appears in the
``21-50`` bin there while containing no object larger than 3 pixels. Both
numbers are wanted, and conflating them overstates the target size by an order
of magnitude.

Run from the repository root:
    python -m src.validation.target_geometry
    python -m src.validation.target_geometry --splits test --connectivity 8
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from src.data.dataset_loader import _resolve_patch
from src.validation.bootstrap import OUTPUT_DIR, PATCHES_ROOT, SPLITS_DIR

# MARIDA class 1. Everything else annotated is a negative; 0 is nodata.
DEBRIS_CLASS = 1

# Receptive fields of the four compared models, in pixels: the Random Forest
# sees one, the window CNNs 16 and 32, the U-Net the whole 256 px patch.
DEFAULT_WINDOWS = (1, 16, 32, 256)

# 4-connectivity treats diagonal touching as separate objects, 8-connectivity
# joins them. Reported both ways because a two-pixel diagonal streak is one
# slick to a human reader and two components to ``ndimage.label`` at 4.
STRUCTURES = {
    4: np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool),
    8: np.ones((3, 3), dtype=bool),
}


def patch_components(mask: np.ndarray, connectivity: int = 4):
    """
    Connected-component sizes and interior-pixel count for one patch mask.

    The interior is the erosion of the mask by the connectivity structure: a
    debris pixel all of whose neighbours are also debris. A component of size 1
    or 2 can never contribute one, which is the point being measured.

    Returns:
        sizes: int array, one entry per component, in label order.
        n_interior: int, debris pixels surviving a one-pixel erosion.
    """
    if connectivity not in STRUCTURES:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    st = STRUCTURES[connectivity]
    if not mask.any():
        return np.zeros(0, dtype=np.int64), 0
    labelled, n = ndimage.label(mask, structure=st)
    sizes = np.bincount(labelled.ravel())[1:].astype(np.int64)
    n_interior = int(ndimage.binary_erosion(mask, structure=st).sum())
    return sizes, n_interior


def window_dilution(mask: np.ndarray, window: int) -> np.ndarray:
    """
    For each debris pixel, the debris fraction of the window x window box on it.

    This is the share of a model's receptive field that carries signal. A
    window of 1 is by definition 1.0; at 256 on a 256x256 patch it is the
    patch-level debris density. Computed from the mask rather than from the
    component size, so co-occurring components in the same box are counted.

    Boxes are clipped at the patch edge (``mode="constant"``), which matches how
    the window CNNs pad and slightly understates the fraction for targets near a
    border.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if not mask.any():
        return np.zeros(0, dtype=np.float64)
    if window == 1:
        return np.ones(int(mask.sum()), dtype=np.float64)
    frac = ndimage.uniform_filter(mask.astype(np.float64), size=window,
                                  mode="constant", cval=0.0)
    return frac[mask]


def collect_geometry(split: str = "test", connectivity: int = 4,
                     windows=DEFAULT_WINDOWS, patches_root: str = PATCHES_ROOT,
                     splits_dir: str = SPLITS_DIR) -> dict:
    """
    Walk a split and gather component sizes, interiors and window dilutions.

    Reads only the class mask, so it needs neither the band stack nor a GPU.
    Deliberately parallel to the other validation collectors: one pass, a dict
    of flat arrays, and every downstream summary a pure function of that dict.
    """
    split_file = os.path.join(splits_dir, f"{split}_X.txt")
    with open(split_file) as f:
        patch_ids = [ln.strip() for ln in f if ln.strip()]

    sizes, comp_patch = [], []
    dil = {w: [] for w in windows}
    n_debris = n_interior = n_with_debris = n_missing = 0

    for i, pid in enumerate(patch_ids):
        scene_dir, full_pid = _resolve_patch(Path(patches_root), pid)
        cl_path = scene_dir / f"{full_pid}_cl.tif"
        if not cl_path.exists():
            n_missing += 1
            continue
        with rasterio.open(cl_path) as src:
            label = src.read(1)
        mask = (label == DEBRIS_CLASS)
        if not mask.any():
            continue
        n_with_debris += 1
        s, interior = patch_components(mask, connectivity)
        sizes.append(s)
        comp_patch.append(np.full(len(s), i, dtype=np.int32))
        n_debris += int(mask.sum())
        n_interior += interior
        for w in windows:
            dil[w].append(window_dilution(mask, w))

    if n_missing:
        print(f"Warning: {n_missing}/{len(patch_ids)} patches not found "
              f"under {patches_root}")

    cat = lambda xs, dt: (np.concatenate(xs).astype(dt) if xs
                          else np.zeros(0, dtype=dt))
    return {
        "split": split,
        "connectivity": connectivity,
        "component_sizes": cat(sizes, np.int64),
        "component_patch": cat(comp_patch, np.int32),
        "dilution": {w: cat(dil[w], np.float64) for w in windows},
        "n_debris_pixels": n_debris,
        "n_interior_pixels": n_interior,
        "n_patches": len(patch_ids),
        "n_patches_with_debris": n_with_debris,
    }


def size_distribution(sizes: np.ndarray, n_debris: int) -> dict:
    """
    Components per size, with the cumulative share of debris *pixels*.

    Two denominators are in play and they say different things: 137 of 236 test
    components are single pixels (58% of components), which accounts for 36% of
    debris pixels. Both are reported; quoting only the first overstates how
    pointlike the data is, quoting only the second understates it.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    if sizes.size == 0:
        return {"by_size": [], "n_components": 0, "largest_component": 0,
                "median_component": None, "mean_component": None}
    uniq, counts = np.unique(sizes, return_counts=True)
    cum = np.cumsum(uniq * counts)
    total = int(sizes.sum()) or 1
    return {
        "by_size": [
            {"size": int(s), "n_components": int(c),
             "share_of_components": float(c / len(sizes)),
             "cumulative_share_of_pixels": float(k / total)}
            for s, c, k in zip(uniq, counts, cum)],
        "n_components": int(len(sizes)),
        "largest_component": int(sizes.max()),
        "median_component": float(np.median(sizes)),
        "mean_component": float(sizes.mean()),
        "pixels_accounted_for": int(sizes.sum()),
        "pixels_annotated": int(n_debris),
    }


def interior_fraction(n_debris: int, n_interior: int) -> dict:
    """
    Share of debris pixels that survive a one-pixel erosion.

    Zero on the test split. That is the number which makes an edge-detection or
    boundary-loss reformulation equivalent to plain segmentation rather than an
    alternative to it.
    """
    n_debris = int(n_debris)
    n_interior = int(n_interior)
    return {
        "debris_pixels": n_debris,
        "interior_pixels": n_interior,
        "boundary_pixels": n_debris - n_interior,
        "interior_share": float(n_interior / n_debris) if n_debris else None,
        "boundary_share": (float((n_debris - n_interior) / n_debris)
                           if n_debris else None),
    }


def context_dilution(dilution: dict) -> dict:
    """
    Median and mean share of each receptive field occupied by debris.

    The reciprocal is the more readable form: at a 32 px window a median test
    target fills one part in n of what the model sees. Any architecture that
    pools or embeds over a region pays this ratio before it begins.
    """
    out = {}
    for w, v in sorted(dilution.items()):
        v = np.asarray(v, dtype=np.float64)
        if v.size == 0:
            out[str(w)] = {"window": int(w), "median": None, "mean": None,
                           "one_part_in": None, "n_debris_pixels": 0}
            continue
        med = float(np.median(v))
        out[str(w)] = {
            "window": int(w),
            "window_area": int(w) ** 2,
            "median": med,
            "mean": float(v.mean()),
            "one_part_in": (float(1.0 / med) if med > 0 else None),
            "n_debris_pixels": int(v.size),
        }
    return out


def summarise(geo: dict) -> dict:
    """Assemble the three summaries for one collected split."""
    return {
        "split": geo["split"],
        "connectivity": geo["connectivity"],
        "n_patches": geo["n_patches"],
        "n_patches_with_debris": geo["n_patches_with_debris"],
        "size_distribution": size_distribution(geo["component_sizes"],
                                               geo["n_debris_pixels"]),
        "interior": interior_fraction(geo["n_debris_pixels"],
                                      geo["n_interior_pixels"]),
        "context_dilution": context_dilution(geo["dilution"]),
    }


def _print_report(res: dict) -> None:
    for split, r in res["splits"].items():
        sd, it = r["size_distribution"], r["interior"]
        print(f"\n=== {split} split ({r['connectivity']}-connectivity) ===\n")
        print(f"  {it['debris_pixels']:,} debris pixels in "
              f"{sd['n_components']:,} connected components, over "
              f"{r['n_patches_with_debris']}/{r['n_patches']} patches")
        print(f"  largest component {sd['largest_component']} px, "
              f"median {sd['median_component']:.0f} px, "
              f"mean {sd['mean_component']:.2f} px")
        print(f"  interior pixels (survive a 1 px erosion): "
              f"{it['interior_pixels']:,} = {it['interior_share']:.1%}")
        print(f"  boundary pixels:                          "
              f"{it['boundary_pixels']:,} = {it['boundary_share']:.1%}")

        print("\n  size  components   % of components   cum. % of debris px")
        for row in sd["by_size"]:
            if row["size"] <= 8 or row["size"] == sd["largest_component"]:
                print(f"  {row['size']:>4}  {row['n_components']:>10,}   "
                      f"{row['share_of_components']:>15.1%}   "
                      f"{row['cumulative_share_of_pixels']:>18.1%}")

        print("\n  receptive field   debris share of window   one part in")
        for _, d in sorted(r["context_dilution"].items(),
                           key=lambda kv: kv[1]["window"]):
            if d["median"] is None:
                continue
            print(f"  {d['window']:>13} px   {d['median']:>21.4%}   "
                  f"{d['one_part_in']:>11,.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    parser.add_argument("--connectivity", type=int, default=4, choices=(4, 8))
    parser.add_argument("--windows", nargs="*", type=int,
                        default=list(DEFAULT_WINDOWS))
    parser.add_argument("--patches-root", default=PATCHES_ROOT)
    parser.add_argument("--splits-dir", default=SPLITS_DIR)
    parser.add_argument("--out", default=os.path.join(OUTPUT_DIR,
                                                      "target_geometry.json"))
    args = parser.parse_args()

    res = {"splits": {}, "connectivity": args.connectivity,
           "windows": args.windows,
           "note": "Component sizes are per connected component. "
                   "error_analysis.recall_by_slick_size bins on debris pixels "
                   "per patch, which is a different and much larger quantity."}
    for split in args.splits:
        geo = collect_geometry(split, connectivity=args.connectivity,
                               windows=tuple(args.windows),
                               patches_root=args.patches_root,
                               splits_dir=args.splits_dir)
        res["splits"][split] = summarise(geo)

    _print_report(res)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nTarget geometry saved to: {args.out}")


if __name__ == "__main__":
    main()
