"""
Is a variance-optimal compression of the band stack adequate for rare-target
detection? No -- and the margin is large enough to measure.

A natural way to reuse a network pretrained on three-channel imagery is to
compress the seven RF bands to three principal components and treat them as RGB.
This module tests that proposal, and its answer doubles as the quantitative form
of a claim the thesis makes qualitatively in the band discussion: the
discriminative information in Sentinel-2 marine imagery does not live where the
variance is.

Three principal components retain **99.6%** of the variance of the annotated
training pixels. They retain **5%** of the FDI direction. The reason is that
PCA maximises reconstruction, not separability, and debris is 0.45% of the
annotated pixels, so it contributes essentially nothing to the covariance. The
leading component is brightness -- 95.8% of all variation and an AUC for debris
of 0.504, which is chance. The FDI direction turns out to sit almost entirely
in PC5, at 0.05% of the variance: the fifth of seven, and the second one a
three-component projection throws away.

What makes this a *measurement* rather than an observation is that FDI is linear
in the bands, so it is a fixed direction in band space and its retention under a
k-component projection has a closed form. :func:`direction_retention` computes
it. NDVI is a ratio and therefore has no such direction; it is offered as a
feature but not as a geometry.

The consequence for the RGB-pretrained proposal is specific. Trained on three
components alone the Random Forest collapses from F1 0.692 to 0.272; restoring
FDI as a fourth channel recovers all of it, 0.707. So the compression is not
lossy *provided the physics-derived channel is carried separately* -- which
means, for a network with a pretrained three-channel encoder and one extra
input, that every bit of the debris signal rides in the one channel whose
pretrained weights transfer least, and the pretrained encoder is applied to the
channels worth F1 0.272. Capacity would be allocated in inverse proportion to
information.

The full-rank row is a control with a sting in it. A seven-component PCA
discards nothing -- it is a pure rotation -- so a *linear* model scores it
identically to the raw bands, and ``tests/test_pca_ablation.py`` asserts exactly
that as the pipeline check. A Random Forest is not rotation-invariant: its
splits are axis-aligned, so rotating the feature space costs it F1 0.692 ->
0.672 with no information lost at all. Two things follow. The comparisons below
are confounded by that effect at roughly the 0.02 level, which is well inside
the 0.082 minimum detectable difference established in the power analysis and so
cannot be separated on this benchmark. And the raw reflectance axes are
themselves informative to a tree -- the bands are not an arbitrary basis.

Run from the repository root:
    python -m src.validation.pca_ablation
    python -m src.validation.pca_ablation --n-components 2 --seed 1
"""

import argparse
import json
import os

import numpy as np

from src.data.dataset_loader import RF_BANDS, load_split
from src.features.spectral_indices import WAVELENGTHS
from src.validation.bootstrap import OUTPUT_DIR, PATCHES_ROOT, SPLITS_DIR
from src.validation.bootstrap import metrics_from_counts

DEBRIS_CLASS = 1

# The feature sets compared, in reporting order. "pca{k}" is the proposal under
# test; "bands" is what the Random Forest baseline actually uses; "pca_full" is
# the lossless-rotation invariant.
FEATURE_SETS = ["bands", "pca", "pca+fdi", "pca+ndvi", "pca+fdi+ndvi", "pca_full"]


def fdi_direction(bands: list[str] = None) -> np.ndarray:
    """
    FDI as a unit-free coefficient vector over ``bands``.

    FDI = B08 - [B06 + (B11 - B06) * s], so in band space

        w[B08] = 1,  w[B06] = -(1 - s),  w[B11] = -s,  s = (l_B08 - l_B04)
                                                           / (l_B11 - l_B04)

    matching :func:`src.features.spectral_indices.compute_fdi`, which anchors
    the baseline at the red edge but keeps the published RED/NIR/SWIR1
    interpolation weight. The coefficients sum to zero: FDI is a contrast, so a
    uniform brightness change leaves it untouched -- which is precisely why it
    is near-orthogonal to the leading principal component.

    Raises:
        ValueError: if any of B06, B08 or B11 is absent from ``bands``.
    """
    bands = list(bands or RF_BANDS)
    need = ("B06", "B08", "B11")
    missing = [b for b in need if b not in bands]
    if missing:
        raise ValueError(f"FDI needs {need}; missing {missing} from {bands}")
    s = ((WAVELENGTHS["B08"] - WAVELENGTHS["B04"])
         / (WAVELENGTHS["B11"] - WAVELENGTHS["B04"]))
    w = np.zeros(len(bands), dtype=np.float64)
    w[bands.index("B08")] = 1.0
    w[bands.index("B06")] = -(1.0 - s)
    w[bands.index("B11")] = -s
    return w


def ndvi_feature(X: np.ndarray, bands: list[str] = None) -> np.ndarray:
    """NDVI per pixel. A ratio, so it has no direction in band space."""
    bands = list(bands or RF_BANDS)
    nir, red = X[:, bands.index("B08")], X[:, bands.index("B04")]
    return (nir - red) / (nir + red + 1e-12)


def fit_pca(X: np.ndarray) -> dict:
    """
    Mean-centred covariance PCA, components ordered by descending variance.

    Covariance rather than correlation: the bands are all surface reflectance in
    the same units, so standardising them would impose a scale choice the data
    does not call for. Components are sign-ambiguous by construction, which is
    why every downstream use takes an absolute value or a norm.
    """
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    cov = np.cov(X - mu, rowvar=False)
    ev, V = np.linalg.eigh(cov)
    order = np.argsort(ev)[::-1]
    ev, V = ev[order], V[:, order]
    return {"mean": mu, "components": V, "eigenvalues": ev,
            "explained_variance_ratio": ev / ev.sum()}


def project(X: np.ndarray, pca: dict, k: int) -> np.ndarray:
    """Project onto the leading ``k`` components."""
    return (np.asarray(X, dtype=np.float64) - pca["mean"]) @ pca["components"][:, :k]


def direction_retention(w: np.ndarray, pca: dict, k: int) -> dict:
    """
    How much of a band-space direction survives a k-component projection.

    The retained fraction is ``|V_k V_k^T w| / |w|``: the norm of w's orthogonal
    projection onto the span of the leading k components, relative to w. It is
    1.0 when w lies in the span and 0.0 when w is orthogonal to it. Per-component
    cosines are reported alongside so the reader can see *which* component holds
    the direction, which is the surprising part -- for FDI it is PC5, at 0.05%
    of the variance.
    """
    w = np.asarray(w, dtype=np.float64)
    norm = np.linalg.norm(w)
    if norm == 0:
        raise ValueError("direction vector is all zeros")
    V = pca["components"]
    Vk = V[:, :k]
    retained = float(np.linalg.norm(Vk @ (Vk.T @ w)) / norm)
    evr = pca["explained_variance_ratio"]
    return {
        "n_components": int(k),
        "retained_fraction": retained,
        "variance_retained": float(evr[:k].sum()),
        "per_component": [
            {"component": int(j + 1),
             "abs_cosine": float(abs(V[:, j] @ w) / norm),
             "explained_variance_ratio": float(evr[j])}
            for j in range(V.shape[1])],
    }


def build_features(X: np.ndarray, pca: dict, kind: str, k: int = 3,
                   bands: list[str] = None) -> np.ndarray:
    """Assemble one named feature set from the raw band matrix."""
    bands = list(bands or RF_BANDS)
    if kind == "bands":
        return np.asarray(X, dtype=np.float64)
    if kind == "pca_full":
        return project(X, pca, X.shape[1])
    if not kind.startswith("pca"):
        raise ValueError(f"unknown feature set {kind!r}")
    cols = [project(X, pca, k)]
    extras = kind.split("+")[1:]
    for e in extras:
        if e == "fdi":
            cols.append((np.asarray(X, float) @ fdi_direction(bands))[:, None])
        elif e == "ndvi":
            cols.append(ndvi_feature(X, bands)[:, None])
        else:
            raise ValueError(f"unknown extra channel {e!r} in {kind!r}")
    return np.hstack(cols)


def pixel_matrix(split: str, bands: list[str] = None,
                 patches_root: str = PATCHES_ROOT,
                 splits_dir: str = SPLITS_DIR):
    """
    Every annotated pixel of a split as rows of band reflectance.

    The ``valid`` mask is MARIDA's own -- class > 0 -- plus a finiteness check,
    matching the mask used by every other module in this package so the scores
    are comparable with the headline table. NaN patches are a known MARIDA
    quirk and are dropped per pixel rather than per patch.
    """
    bands = list(bands or RF_BANDS)
    imgs, labs = load_split(patches_root,
                            os.path.join(splits_dir, f"{split}_X.txt"),
                            bands=bands)
    X, Y = [], []
    for arr, lab in zip(imgs, labs):
        m = (lab > 0) & np.isfinite(arr).all(axis=0)
        X.append(arr[:, m].T)
        Y.append(lab[m])
    X = np.concatenate(X).astype(np.float64)
    Y = np.concatenate(Y)
    return X, Y


def evaluate_feature_sets(Xtr, ytr, Xte, yte, pca, k=3, bands=None,
                          sets=None, seed=0, n_estimators=200, max_depth=20):
    """
    Train the baseline Random Forest on each feature set and score the test split.

    Hyperparameters mirror ``src/models/random_forest.py`` (200 trees, depth 20,
    balanced class weights) so the "bands" row is the baseline configuration and
    not a separately tuned model. The forest is not rotation-invariant, so a
    full-rank PCA row does not reproduce the raw-band row; see the module
    docstring. Scores use ``metrics_from_counts``, the same
    definitions as the bootstrap, at the default 0.5 decision rule -- absolute
    values therefore sit below the tuned headline figure, and only the
    differences between rows are being claimed.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    out = {}
    for kind in (sets or FEATURE_SETS):
        A = build_features(Xtr, pca, kind, k, bands)
        B = build_features(Xte, pca, kind, k, bands)
        sc = StandardScaler().fit(A)
        clf = RandomForestClassifier(n_estimators=n_estimators,
                                     max_depth=max_depth,
                                     class_weight="balanced", n_jobs=-1,
                                     random_state=seed).fit(sc.transform(A), ytr)
        pred = clf.predict(sc.transform(B)).astype(bool)
        tp = int((pred & yte).sum())
        fp = int((pred & ~yte).sum())
        fn = int((~pred & yte).sum())
        m = metrics_from_counts(tp, fp, fn)
        out[kind] = {"n_features": int(A.shape[1]), "tp": tp, "fp": fp, "fn": fn,
                     **{key: float(v) for key, v in m.items()}}
    return out


def single_feature_auc(X, y, pca, k=3, bands=None) -> dict:
    """
    ROC AUC of each candidate channel on its own, debris against all else.

    Reported because it isolates the claim from anything the Random Forest does:
    PC1 carries 95.8% of the variance and separates debris at AUC 0.504, which is
    chance, while FDI alone reaches 0.956. Components are sign-ambiguous, so each
    is scored in both orientations and the better taken.
    """
    from sklearn.metrics import roc_auc_score

    bands = list(bands or RF_BANDS)
    Z = project(X, pca, X.shape[1])
    out = {"fdi": float(roc_auc_score(y, np.asarray(X, float) @ fdi_direction(bands))),
           "ndvi": float(roc_auc_score(y, ndvi_feature(X, bands)))}
    for j in range(min(k, Z.shape[1])):
        a = roc_auc_score(y, Z[:, j])
        out[f"pc{j + 1}"] = float(max(a, 1.0 - a))
    return out


def _print_report(res: dict) -> None:
    ret = res["fdi_retention"]
    evr = [p["explained_variance_ratio"] for p in ret["per_component"]]
    print("\n=== explained variance ===\n")
    print("  " + "  ".join(f"PC{i + 1} {v:7.3%}" for i, v in enumerate(evr)))
    print(f"\n  leading {ret['n_components']} components retain "
          f"{ret['variance_retained']:.4%} of the variance")
    print(f"  ...and {ret['retained_fraction']:.2%} of the FDI direction")

    print("\n=== where the FDI direction lives ===\n")
    print("  component   |cos(w, PC)|   explained variance")
    for p in ret["per_component"]:
        mark = "  <--" if p["abs_cosine"] == max(
            q["abs_cosine"] for q in ret["per_component"]) else ""
        print(f"  {p['component']:>9}   {p['abs_cosine']:>11.3f}   "
              f"{p['explained_variance_ratio']:>19.3%}{mark}")

    if res.get("single_feature_auc"):
        print("\n=== single-feature AUC (debris vs all other annotated px) ===\n")
        for name, v in res["single_feature_auc"].items():
            print(f"  {name:<8} {v:.4f}")

    print("\n=== Random Forest, scored on the test split ===\n")
    labels = {"bands": f"{res['n_bands']} raw bands",
              "pca": f"{res['n_components']} PCs",
              "pca+fdi": f"{res['n_components']} PCs + FDI",
              "pca+ndvi": f"{res['n_components']} PCs + NDVI",
              "pca+fdi+ndvi": f"{res['n_components']} PCs + FDI + NDVI",
              "pca_full": f"{res['n_bands']} PCs (full-rank rotation)"}
    print(f"  {'input':<30} {'P':>7} {'R':>7} {'F1':>7} {'IoU':>7}")
    for kind, m in res["feature_sets"].items():
        print(f"  {labels.get(kind, kind):<30} {m['precision']:>7.3f} "
              f"{m['recall']:>7.3f} {m['f1']:>7.3f} {m['iou']:>7.3f}")

    fs = res["feature_sets"]
    if "bands" in fs and "pca_full" in fs:
        cost = fs["bands"]["f1"] - fs["pca_full"]["f1"]
        print(f"\n  rotation alone costs the forest {cost:+.3f} F1 with no "
              f"information discarded")
        print("  (axis-aligned splits: the raw band axes are informative to a "
              "tree, so every\n   row above carries this confound at roughly "
              "the same scale)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-components", type=int, default=3,
                        help="components kept by the compression under test.")
    parser.add_argument("--bands", nargs="*", default=RF_BANDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-auc", action="store_true",
                        help="skip the single-feature AUC block.")
    parser.add_argument("--patches-root", default=PATCHES_ROOT)
    parser.add_argument("--splits-dir", default=SPLITS_DIR)
    parser.add_argument("--out", default=os.path.join(OUTPUT_DIR,
                                                      "pca_ablation.json"))
    args = parser.parse_args()

    bands = list(args.bands)
    Xtr, Ytr = pixel_matrix("train", bands, args.patches_root, args.splits_dir)
    Xte, Yte = pixel_matrix("test", bands, args.patches_root, args.splits_dir)
    ytr, yte = (Ytr == DEBRIS_CLASS), (Yte == DEBRIS_CLASS)
    print(f"train {Xtr.shape[0]:,} px / {ytr.sum():,} debris "
          f"({ytr.mean():.3%})  |  test {Xte.shape[0]:,} px / "
          f"{yte.sum():,} debris ({yte.mean():.3%})")

    pca = fit_pca(Xtr)
    k = args.n_components
    res = {
        "bands": bands,
        "n_bands": len(bands),
        "n_components": k,
        "seed": args.seed,
        "explained_variance_ratio": pca["explained_variance_ratio"].tolist(),
        "fdi_coefficients": dict(zip(bands, fdi_direction(bands).tolist())),
        "fdi_retention": direction_retention(fdi_direction(bands), pca, k),
        "single_feature_auc": (None if args.no_auc else
                               single_feature_auc(Xtr, ytr, pca, k, bands)),
        "feature_sets": evaluate_feature_sets(Xtr, ytr, Xte, yte, pca, k, bands,
                                              seed=args.seed),
        "n_train_pixels": int(Xtr.shape[0]),
        "n_test_pixels": int(Xte.shape[0]),
        "n_train_debris": int(ytr.sum()),
        "n_test_debris": int(yte.sum()),
        "note": "PCA fitted on train-split annotated pixels only. Random "
                "Forest at the baseline configuration and a 0.5 decision rule, "
                "so absolute scores sit below the tuned headline figure; the "
                "differences between rows are what is claimed.",
    }

    _print_report(res)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nPCA ablation saved to: {args.out}")


if __name__ == "__main__":
    main()
