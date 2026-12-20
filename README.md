# Marine Plastic Detection

Master's thesis project: validation and comparison of three models for detecting marine plastic debris in Sentinel-2 imagery using the [MARIDA Benchmark Dataset](https://github.com/marine-debris/marine-debris.github.io).

> **Remaining work is planned in [`REVISED_PLAN.md`](REVISED_PLAN.md)** (which
> supersedes the order of work in [`NEXT_STEPS.md`](NEXT_STEPS.md)) — a 7-band
> U-Net retrain, a loss-objective ablation, and the three-model bootstrap. All
> three models are now implemented. Read both before changing the U-Net
> objective or the reported metrics; they record the derivations behind those
> decisions.

## Models compared

1. **Random Forest** — traditional machine learning baseline (pixel-wise classification)
2. **U-Net / ResNet** — standard deep learning model (segmentation or classification)
3. **Custom CNN** — bespoke architecture; a W x W window classifier that labels the
   window's centre pixel, so it is scored on the same pixels as the other two

## Repository structure

```
marine-plastic-detection/
├── data/
│   ├── raw/             # MARIDA dataset (not in git)
│   │   ├── patches/     # Per-patch sub-folders with .tif bands + labels
│   │   └── splits/      # train_X.txt, val_X.txt, test_X.txt
│   └── processed/       # Cached features, preprocessed arrays
│
├── notebooks/
│   └── data_exploration.ipynb
│
├── src/
│   ├── data/
│   │   ├── dataset_loader.py    # Loads Sentinel-2 patches and labels
│   │   ├── patch_dataset.py     # PyTorch Dataset (dense masks) for U-Net
│   │   └── window_dataset.py    # PyTorch Dataset (W x W window per labelled pixel) for the CNN
│   ├── features/
│   │   └── spectral_indices.py  # NDVI, FDI, NDWI computation
│   ├── models/
│   │   ├── random_forest.py     # RF baseline (Model 1)
│   │   ├── unet.py              # U-Net (Model 2) + checkpoint save/load
│   │   └── custom_cnn.py        # WindowCNN centre-pixel classifier (Model 3) + checkpoint I/O
│   ├── training/
│   │   ├── train.py             # RF training entrypoint
│   │   ├── train_unet.py        # U-Net training entrypoint
│   │   ├── sweep_unet.py        # Multi-seed U-Net sweep (mean±std reporting)
│   │   ├── sweep_rf.py          # Multi-seed RF sweep (error bars for the baseline)
│   │   ├── train_cnn.py         # Window CNN training entrypoint
│   │   └── sweep_cnn.py         # Multi-seed window CNN sweep (one per window size)
│   ├── validation/
│   │   ├── metrics.py           # Precision, Recall, F1, IoU, MCC, balanced acc + confusion matrix
│   │   ├── report.py            # One-page PDF evaluation report (matplotlib)
│   │   ├── evaluate.py          # RF test-set evaluation entrypoint
│   │   ├── evaluate_unet.py     # U-Net test-set evaluation entrypoint
│   │   ├── evaluate_cnn.py      # Window CNN test-set evaluation entrypoint
│   │   ├── ablation_features.py # RQ2 feature ablation (bands vs indices vs spatial)
│   │   ├── threshold.py         # Decision-threshold selection on val, all 4 models
│   │   ├── bootstrap.py         # Patch-level bootstrap CIs + paired model contrast
│   │   ├── power_analysis.py    # Minimum detectable effect + effective sample size
│   │   ├── error_analysis.py    # FP by true class, error overlap, per-scene F1
│   │   ├── target_geometry.py   # Component sizes, interior fraction, context dilution
│   │   ├── pca_ablation.py      # Does variance-optimal band compression keep the signal?
│   │   └── figures.py           # The nine thesis figures — run AFTER evaluate_unet
│   └── inference/
│       ├── export_predictions.py       # Export RF GeoTIFFs for QGIS
│       └── export_predictions_unet.py  # Export U-Net GeoTIFFs for QGIS
│
├── docs/
│   └── mados_audit.md   # Why the MADOS benchmark was audited but not adopted
├── tests/               # pytest suite (79 tests: losses, geometry, PCA, power, errors)
├── pytest.ini           # testpaths = tests  (NOT test/, the artifacts dir)
├── test/data/           # Run artifacts (gitignored): model/, val/, outputs/
├── configs/             # YAML / JSON config files (future use)
├── environment.yml      # Conda env definition (sole source of truth for deps)
├── .gitignore
└── README.md
```

## Setup

Dependencies are managed via a single conda environment.

```bash
# Create and activate the environment
conda env create -f environment.yml
conda activate marine-debris

# Later, to pick up updated pins:
conda env update -f environment.yml --prune
```

The env includes the geospatial stack (rasterio/GDAL/geopandas) on conda-forge,
PyTorch 2.3 with CUDA 12.1, and segmentation-models-pytorch / albumentations /
torchmetrics for the deep learning models. Python is pinned to 3.11.

## Data preparation

1. Download the MARIDA dataset from [Zenodo](https://zenodo.org/record/5151941).
2. Unzip into `data/raw/` so the structure is:
   ```
   data/raw/patches/S2_<DATE>_<TILE>/
       S2_<DATE>_<TILE>_<CROP>.tif        # 256x256, 11 bands stacked
       S2_<DATE>_<TILE>_<CROP>_cl.tif     # 256x256 class mask (0..15)
       S2_<DATE>_<TILE>_<CROP>_conf.tif   # 256x256 confidence mask
   data/raw/splits/train_X.txt            # one patch ID per line; no "S2_" prefix
   data/raw/splits/val_X.txt
   data/raw/splits/test_X.txt
   ```
   1,381 patches across 63 scenes (694 train / 328 val / 359 test).
3. MARIDA's stacked GeoTIFF has 11 Sentinel-2 bands in this order:
   `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12` (B09 and B10 omitted).
   `dataset_loader.load_patch` defaults to the 6-band subset
   `[B02, B03, B04, B08, B11, B12]` used by the RF baseline; pass
   `bands=MARIDA_BAND_ORDER` for the full stack.

## MARIDA class IDs

| ID | Class                    |
|----|--------------------------|
| 0  | Nodata (excluded)        |
| 1  | Marine Debris            |
| 2  | Dense Sargassum          |
| 3  | Sparse Sargassum         |
| 4  | Natural Organic Material |
| 5  | Ship                     |
| 6  | Clouds                   |
| 7  | Marine Water             |
| 8  | Sediment-Laden Water     |
| 9  | Foam                     |
| 10 | Turbid Water             |
| 11 | Shallow Water            |
| 12 | Waves                    |
| 13 | Cloud Shadows            |
| 14 | Wakes                    |
| 15 | Mixed Water              |

For binary classification, class `1` is treated as the positive class (debris) by default.

## Running the Random Forest baseline

From the repository root:

```bash
python -m src.training.train
```

Outputs:
- Trained model:      `test/data/model/rf_baseline_rf.joblib`
- Fitted scaler:      `test/data/model/rf_baseline_scaler.joblib`
- Validation metrics: `test/data/val/rf_baseline_val_metrics.json` (+ `_report.txt`)
- PDF report:         `test/data/val/rf_baseline_val_report.pdf`
- Console report:     precision / recall / F1 on validation set

Validation metrics are computed on **all valid pixels** of the val split (no
subsampling), so they are directly comparable to the test-set numbers.

## Test-set evaluation

Evaluate the trained model on the held-out test split (all valid pixels, no
subsampling):

```bash
python -m src.validation.evaluate
```

Outputs the sklearn classification report and debris-class precision / recall /
F1 / IoU to the console, and saves them to
`test/data/outputs/rf_baseline_test_metrics.json` (+ `_report.txt`), plus a one-page
PDF summary (metrics table, confusion-matrix heatmap, classification report) at
`test/data/outputs/rf_baseline_test_report.pdf`.

## Inspecting predictions in QGIS

Export per-patch classification maps as georeferenced GeoTIFFs that overlay the
source Sentinel-2 imagery:

```bash
python -m src.inference.export_predictions --split test
# or choose a split / output location:
python -m src.inference.export_predictions --split val --out-dir test/data/outputs/predictions
```

Each `<patch>_pred.tif` is written to `test/data/outputs/predictions/` as a single-band
`uint8` raster carrying the source patch's CRS and transform. Pixel values:
`0` = non-debris, `1` = debris, `255` = nodata. An embedded colormap renders
debris in red with everything else transparent, so the layer drops cleanly on
top of a basemap in QGIS.

## U-Net segmentation model

A second baseline: a from-scratch U-Net that solves the **same binary
debris/non-debris task** on the same MARIDA splits, but end-to-end from the raw
6-band patches (it learns spatial context, unlike the pixel-wise RF).

```bash
# train (writes checkpoint + validation metrics/report/PDF)
python -m src.training.train_unet                 # 80 epochs, early-stop on val F1
python -m src.training.train_unet --epochs 30     # shorter run

# evaluate on the test split
python -m src.validation.evaluate_unet

# export test predictions for QGIS
python -m src.inference.export_predictions_unet --split test
```

Outputs (mirroring the RF layout):
- Checkpoint:          `test/data/model/unet_baseline.pt` (weights + normalization stats)
- Validation metrics:  `test/data/val/unet_val_metrics.json` (+ `_report.txt`, `_report.pdf`)
- Test metrics:        `test/data/outputs/unet_test_metrics.json` (+ `_report.txt`, `_report.pdf`)
- Predictions:         `test/data/outputs/predictions_unet/` (same GeoTIFF format as the RF exporter)

Training details: per-channel normalization (stats computed on the train split),
masked `BCEWithLogitsLoss` + soft-Dice (nodata pixels excluded; `pos_weight`
capped to keep the extreme debris imbalance stable), Adam + gradient clipping,
early stopping on validation debris-F1. A handful of MARIDA patches contain
NaN pixels; these are sanitized to zero after normalization so they cannot
poison the convolutions.

### Reproducibility: report seeds, not single runs

The test split carries **381 debris pixels among 194,863 valid ones**, so a
single training run measures the seed as much as the model. U-Net results are
therefore reported as mean ± SD over five seeds:

```bash
python -m src.training.sweep_unet          # 5 seeds; writes unet_seed_sweep.json
python -m src.training.sweep_rf            # same, for the RF (CPU, minutes)
```

The RF sweep exists so both sides of the comparison are stated the same way — a
single fit compared against a distribution is not a comparison. It varies the
per-patch training subsample *and* the forest's own randomness, with
hyperparameters frozen at the CV winner.

Each seed early-stops on validation F1; the promoted checkpoint (used for the
figures and the prediction exports) is chosen on **validation** F1 alone. The
test split is never consulted in that choice, and validation metrics are
selection scores — not generalization estimates — so they are not quoted here.

Results (debris class, test split — all valid pixels):

Both models over 5 seeds (mean ± SD):

| Model | Precision | Recall | F1 | IoU |
|-------|-----------|--------|------|------|
| Random Forest (7-band + NDVI/FDI, CV-tuned) | 0.808 ± 0.006 | 0.828 ± 0.003 | **0.818 ± 0.003** | 0.692 ± 0.004 |
| U-Net (6-band, from scratch)                | 0.714 ± 0.087 | 0.910 ± 0.021 | **0.798 ± 0.060** | 0.668 ± 0.083 |

Per-seed U-Net test F1 ranges **0.71 – 0.87** (`unet_seed_sweep.json`), while its
validation F1 is near-constant at 0.898 ± 0.006 — the signature of a small
evaluation set, not of unstable training. The RF's spread is **±0.003**, twenty
times tighter (`rf_seed_sweep.json`).

**The two models finish level, and the RF is far more stable.** On F1 and IoU the
gap is smaller than the U-Net's seed spread. What separates them is an
*operating point*, not accuracy: the U-Net trades precision for recall (0.91 vs
0.82, bought at 0.71 vs 0.81). Its recall is above the RF's in every run; its
precision is below the RF mean in four of five (seed 2 reaches 0.813 vs 0.808).

### Statistical comparison (patch-level bootstrap)

```bash
python -m src.validation.bootstrap                 # all four models
python -m src.validation.bootstrap --cnn-ckpt ""   # RF vs U-Net only
```

Resamples the 359 test **patches** with replacement (2,000 times) and recomputes
the metrics. Patches, not pixels: debris occurs in contiguous slicks, so pixels
within a patch are not independent and resampling them would return an interval
several times too narrow. All four models are scored on the same resampled sets,
so every difference is *paired*. Each model's own preprocessing is applied to the
same patch and the same `valid` mask, so a CNN is scored on precisely the pixels
the other models are scored on (verified bit-identical against the training-time
window dataset).

Promoted checkpoints, 95% percentile intervals:

| Model | Context | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| Random Forest | 1 px | 0.805 [0.717, 0.873] | 0.824 [0.755, 0.878] | 0.815 [0.749, 0.863] | 0.687 [0.598, 0.760] |
| CNN-16 | 16 px | 0.786 [0.705, 0.859] | 0.908 [0.819, 0.978] | 0.843 [0.780, 0.897] | 0.728 [0.639, 0.813] |
| CNN-32 | 32 px | 0.760 [0.670, 0.834] | 0.929 [0.865, 0.981] | 0.836 [0.775, 0.887] | 0.718 [0.633, 0.797] |
| U-Net | 256 px | 0.713 [0.600, 0.819] | 0.895 [0.845, 0.940] | 0.794 [0.714, 0.862] | 0.658 [0.555, 0.757] |

Paired contrasts (`paired_deltas` in the JSON holds all six pairs; the three
against the baseline are shown here):

| Contrast | Precision Δ, 95% CI | Recall Δ, 95% CI | F1 Δ, 95% CI |
|---|---|---|---|
| CNN-16 − RF | −0.019 [−0.085, +0.053] | +0.084 [−0.026, +0.184] | +0.028 [−0.040, +0.097] |
| CNN-32 − RF | −0.045 [−0.105, +0.016] | **+0.105 [+0.020, +0.190]** | +0.021 [−0.033, +0.084] |
| U-Net − RF | **−0.092 [−0.162, −0.015]** | **+0.071 [+0.016, +0.138]** | −0.021 [−0.076, +0.036] |

Reading: **no F1 or IoU difference between any pair of the four models is
resolvable on this benchmark** — all six paired F1 intervals include zero,
including CNN-32 vs the U-Net (−0.042 [−0.097, +0.012], P = 7.3%). What context
does buy is visible and monotone in the operating point: as the receptive field
grows 1 → 16 → 32 → 256 px, precision falls 0.805 → 0.786 → 0.760 → 0.713 while
recall rises 0.824 → 0.908 → 0.929 → 0.895. Spatial context trades precision for
recall; it does not raise overall accuracy. Only two of those trades clear the
noise: CNN-32 beats the RF on recall, and the U-Net's precision deficit against
the RF.

The single-model intervals are also wide enough to swallow the differences — each
spans roughly ±0.06 F1 on 381 debris pixels — so this is a statement about what
the benchmark can measure, not a claim that the models are identical.

Note these rows are the **val-selected promoted checkpoints**, which is why they
sit above the 5-seed means above (CNN-16 reads 0.843 here against a 0.806 ± 0.022
mean). Promotion picks the best validation seed, so a promoted row is an
optimistic draw from the seed distribution; quote the sweep means for the models'
performance and these intervals for how precisely *one* checkpoint is pinned.

Note the two uncertainties are distinct and neither subsumes the other. The
bootstrap measures how precisely *one trained model's* score is known on *this*
test set; the seed sweeps measure how much the score moves when you retrain. For
the U-Net the second is the larger of the two (±0.060 vs a ±0.074-wide half-CI);
for the RF it is negligible.

The comparison is in fact slightly worse than a tie for the U-Net. Sweeping the
promoted seed's decision threshold traces its full precision-recall frontier,
and the RF operating point sits **above** that curve: matched at the RF's own
recall (0.824) the U-Net reaches 0.777 precision against the RF's 0.805, and
even at its oracle-best threshold it reaches F1 0.806 against the RF's 0.815.
Threshold-free average precision is 0.815. So for this seed there is no
threshold at which the U-Net dominates the baseline.

The Random Forest uses the red-edge band B06 and a modified FDI (adapted from
Biermann et al., 2020, without the published factor of 10 on the interpolation
term, so values are not comparable with published FDI values), with
hyperparameters selected by cross-validation (best: `max_depth=None,
min_samples_leaf=2, n_estimators=200`). With those hyperparameters frozen it
is refitted over the same five seeds as the U-Net, and the table above reports
the mean and standard deviation.

Two caveats bound all of the above. Evaluation rests on those 381 debris pixels,
so differences of a few hundredths of F1 are not measurable here. And MARIDA
labels only ~0.99% of the pixels in a patch (213,102 of 21,495,808 on the val
split); the rest are *unlabelled*, not verified debris-free, and are excluded
from both loss and metrics. The imbalance these models actually confront is
≈197:1 **among annotated pixels**, and the false-positive rate over open water
is not measured by these experiments at all.

### How small a difference could this have detected? (power analysis)

```bash
python -m src.validation.power_analysis
python -m src.validation.power_analysis --target-f1-delta 0.0228 --compare-n-patches 728
```

The bootstrap above says no F1 difference is resolvable. That invites the
obvious objection — that nothing was found because nothing *could* have been —
and an unquantified caveat is no answer to it. This module answers it with the
**minimum detectable effect**: the smallest true difference the protocol would
resolve, from the SE of the paired contrast, at 80% power. Per-patch confusion
counts are cached to `patch_counts.npz`, so re-running with a different
hypothesis needs neither a GPU nor the checkpoints.

| Metric | Observed spread | MDE(80%) best / mean / worst contrast | MDE ÷ spread |
|---|---|---|---|
| Precision | 0.092 | 0.080 / 0.099 / 0.122 | 1.1× |
| Recall | 0.105 | 0.073 / 0.111 / 0.155 | 1.1× |
| F1 | 0.049 | 0.056 / **0.082** / 0.097 | 1.7× |
| IoU | 0.070 | 0.083 / 0.116 / 0.140 | 1.7× |

Reading: **the benchmark cannot resolve the differences it was built to
measure.** On F1 the mean detectable effect is 0.082, while the four models span
0.049 — and that 0.049 is the spread between *promoted checkpoints*, which is
inflated by seed selection. The spread between 5-seed means is 0.023 (CNN-16
0.806 to CNN-32 0.828), and resolving that would take

| Target F1 Δ | × test patches | Implies |
|---|---|---|
| 0.049 (promoted-checkpoint spread) | 2.8× | ~1,000 patches |
| **0.023 (seed-mean spread)** | **12.9×** (6.0–17.9× across contrasts) | **~4,600 patches** |

The extrapolation is measured rather than assumed: re-running the paired
bootstrap at 0.25×, 0.5×, 1×, 2× and 4× the split gives a fitted exponent of
**−0.506** for F1 against a theoretical −0.5 (precision −0.514, recall −0.475,
IoU −0.497), so SE really does fall as 1/√n here and the multiplier is the
square of the MDE ratio. Draws above 1× assume a larger benchmark drawn from the
same patch distribution; one that annotates systematically harder scenes is not
described by the curve.

**What the 381 debris pixels are actually worth.** Treating them as independent
draws would give a binomial SE of ~0.013–0.020 on recall; the patch bootstrap
gives 0.025–0.040. The ratio of variances is the design effect, and the pixel
count divided by it is the effective sample size:

| Model | Recall: deff → effective n | Precision: deff → effective n |
|---|---|---|
| Random Forest (1 px) | 2.7 → 140 | 3.8 → 102 |
| CNN-16 | 7.3 → **52** | 4.1 → 107 |
| CNN-32 | 5.0 → 76 | 4.3 → 108 |
| U-Net (256 px) | 2.5 → 152 | 7.2 → 67 |

So the test split's 381 annotated debris pixels carry the information of roughly
**52 to 152 independent ones**, depending on the model. That is the single
cleanest statement of the benchmark's limit, and it is why the context curve is
flat: clustering, not pixel count, is the binding constraint.

**Would a bigger benchmark fix it?** Extrapolating to 728 test patches — the
MADOS test split, 2.03× this one — the F1 MDE falls from 0.082 to 0.057, still
2.5× the 0.023 effect being chased. See `docs/mados_audit.md`: MADOS offers
2.7× MARIDA's annotated debris pixels, not the ~90× its distributed dense masks
appear to offer, and it would not make the curve resolvable.

### Why the curve is flat (error analysis)

```bash
python -m src.validation.error_analysis
```

The bootstrap says the models tie; the power analysis says a tie was the only
possible finding. Neither says what the models actually get wrong. This does,
on the same 194,863 annotated test pixels, keeping each pixel's raw MARIDA
class instead of collapsing it to a binary target. The pixel table is cached to
`pixel_table.npz`, so every breakdown after the first is free.

**Water is not the problem.** Of the four largest negative classes —
Sediment-Laden Water (93,037 px), Clouds (32,843), Turbid Water (32,226),
Marine Water (23,443) — every model's false-positive rate is at or below 0.034%.
The 510:1 imbalance is real but it is not where the errors live.

**Two tiny classes own the error budget.** False-positive rate within each class:

| True class | Pixels | RF (1 px) | CNN-16 | CNN-32 | U-Net (256 px) |
|---|---|---|---|---|---|
| 4 Natural Organic Material | 49 | 28.6% | 40.8% | **49.0%** | 46.9% |
| 15 Mixed Water | 92 | 0.0% | 22.8% | **32.6%** | 7.6% |
| 9 Foam | 387 | 1.8% | 1.3% | 0.3% | 3.1% |
| 12 Waves | 1,865 | 0.9% | 1.1% | 1.0% | 2.8% |
| 5 Ship | 1,174 | 2.0% | 0.4% | 1.1% | 2.1% |

Those 141 pixels account for 18% of the RF's false positives, **43%** of
CNN-16's, **48%** of CNN-32's and 22% of the U-Net's. Natural Organic Material
is the one class every model fails on, and the failure gets *worse* with
context, not better: 28.6% → 40.8% → 49.0%. Mixed Water is acquired only by the
window CNNs; the RF never once calls it debris.

**The models do not fail on the same pixels.** Only **11 of 269** false-positive
pixels (4.1%) and **2 of 116** missed debris pixels (1.7%) are wrong for all
four models. Pairwise Jaccard on the false-positive sets runs 0.11 (RF vs
CNN-16) to 0.36 (CNN-16 vs CNN-32) — far above what independent models with the
same error rates would give (coupling 514× to 1,386×, because the marginal rates
are tiny), but still mostly disjoint in absolute terms.

**Recall by slick size reverses the expected ordering.** Binned by how many
debris pixels the patch holds:

| Slick size | Debris px | Patches | RF | CNN-16 | CNN-32 | U-Net |
|---|---|---|---|---|---|---|
| 1–5 px | 203 | 86 | 77.8% | **95.6%** | **96.1%** | 88.7% |
| 6–20 px | 124 | 13 | 82.3% | 90.3% | 92.7% | 86.3% |
| 21–50 px | 54 | 2 | **100.0%** | 74.1% | 81.5% | **100.0%** |

Context helps most where there is least of it to use — isolated debris pixels,
which are 53% of the test split's debris — and the window CNNs give that gain
back on the largest slicks. (The 21–50 bin is two patches; do not over-read it.)

**Reading: context redistributes errors rather than removing them.** The window
CNNs fix most of the RF's Ship, Wakes and Foam confusions and lift small-slick
recall by ~18 points; in exchange they acquire the Mixed Water confusion and
lose ground on large slicks. The net is zero to within the benchmark's
resolution, which is what the flat curve records. Per-scene F1 swings far wider
than any model difference — on `19-9-18_16PDC` the RF scores 0.276 against
CNN-32's 0.930, and on `16-2-18_16PEC` the RF scores 0.941 against CNN-16's
0.476 — so the aggregate ranking is an average over scene-level reversals, not a
stable ordering.

### The targets have no spatial extent (geometry)

```bash
python -m src.validation.target_geometry
```

The error analysis says context redistributes errors; this says why it cannot
do better. Connected components of the debris mask, under 4-connectivity:

| Split | Debris px | Components | Largest | Median | Interior px |
|---|---|---|---|---|---|
| train | 1,943 | 740 | 63 | 2 | 65 (3.3%) |
| val | 1,075 | 449 | 31 | 2 | 33 (3.1%) |
| **test** | **381** | **236** | **8** | **1** | **0 (0.0%)** |

On the test split, eroding the debris mask by one pixel erases it: every
annotated debris pixel is a boundary pixel. 137 components are a single pixel,
and components of two pixels or fewer hold 76% of all debris pixels. There is
no morphology to learn — a one-pixel object has no texture, no elongation and
no characteristic scale — so a wider receptive field can only describe the
surroundings, never the target. The same run measures the dilution that buys:
the median debris pixel is **1 part in 128** of a 16-px window, 1 in 341 at
32 px, and 1 in 16,384 of the U-Net's 256-px patch.

Note the units differ from `error_analysis.recall_by_slick_size`, which bins on
debris pixels **per patch** — a much larger quantity than a component size.

### Variance is not discriminability (PCA)

```bash
python -m src.validation.pca_ablation
```

Tests the recurring proposal to compress the 7 bands to 3 with PCA and feed a
network pretrained on colour imagery. The first three components hold **99.62%**
of the variance and **5.06%** of the FDI direction, which lives almost entirely
in PC5 — the component carrying 0.052% of the variance. Random Forest debris F1
on the test split:

| Feature set | F1 |
|---|---|
| 7 raw bands | 0.692 |
| 3 principal components | **0.272** |
| 3 PCs + FDI | 0.719 |
| 3 PCs + FDI + NDVI | 0.731 |
| 7 PCs (full-rank rotation) | 0.672 |

A compression that keeps 99.6% of the variance destroys debris detectability,
and restoring one physics-derived channel recovers all of it. Two cautions: the
scores use the baseline RF configuration rather than the tuned one, so they sit
below the headline figures and are comparable only with each other; and the
full-rank rotation discards nothing yet still costs 0.020 F1, which measures
the forest's sensitivity to rotation — trees split on axis-aligned thresholds
and are not rotation-invariant, unlike a linear model.

### The decision threshold changes nothing measurable

```bash
python -m src.validation.threshold --model unet --apply-to-test
python -m src.validation.threshold --model rf --criterion recall_constrained --min-recall 0.92
```

Every reported number uses a hard cut of 0.5, which is not obviously right: the
`pos_weight` and Dice terms de-calibrate the output, so `sigmoid(logit)` is not a
posterior, and the reported objective is F1 / IoU rather than 0-1 loss. The cut
was therefore selected properly — maximum IoU on the **validation** split,
frozen, then applied once to test — for all four models rather than one, since a
threshold chosen for one model says nothing about another.

| Model | cut chosen on val | test F1 @ 0.5 | test F1 @ frozen | ΔF1 | seed spread |
|---|---|---|---|---|---|
| Random Forest | 0.46 | 0.8145 | 0.8090 | **−0.0055** | ±0.0031 |
| U-Net | 0.23 | 0.7939 | 0.7965 | +0.0026 | ±0.0602 |
| CNN W=16 | 0.56 | 0.8429 | 0.8456 | +0.0027 | ±0.0218 |
| CNN W=32 | 0.56 | 0.8359 | 0.8431 | +0.0072 | ±0.0093 |

**Tuning the threshold does not change the ranking and barely moves the scores.**
Every shift is an order of magnitude below the 0.082 minimum detectable
difference established by the power analysis, so none of them is resolvable on a
test split holding 381 debris pixels. The sign is not even consistent: three
models gain and the Random Forest loses. For the U-Net and the two window CNNs
the shift sits inside the seed-to-seed spread of the same model, so it is not
distinguishable from retraining noise.

The Random Forest is the exception worth stating plainly. It is by far the most
stable model across seeds (±0.0031), and its loss of 0.0055 F1 *exceeds* that
spread — so for the strongest model in the comparison, a threshold selected
honestly on validation measurably **hurts** on test. That is the cost of a
val/test distribution shift, not a bug in the selection.

0.5 therefore stays the headline for every model, and the frozen cuts are
reported as a secondary operating point only. Two further notes:

- **Validation is now doing three jobs** — early stopping, cross-seed checkpoint
  promotion, and threshold selection. Test is uncontaminated, but validation
  metrics *at the tuned cut* are not a generalisation estimate and are never
  quoted as one.
- **A 0.95 recall floor is unreachable.** `--criterion recall_constrained` is
  implemented and requires an explicit `--min-recall`, but the U-Net tops out at
  0.9386 validation recall at *any* cut, so roughly 6% of debris pixels are never
  recovered however the threshold is set. That is consistent with the geometry
  result above: the targets have no interior, so the pixels lost are boundary
  pixels no cut can reach.

Each run reproduces its model's published 0.5 metrics exactly (RF 0.8145, U-Net
0.7939, CNN-16 0.8429, CNN-32 0.8359), which is what makes the frozen-cut row
comparable with it.

### Feature ablation (RQ2)

```bash
python -m src.validation.ablation_features
```

Isolates the marginal value of the spectral indices and of spatial context, on
the test split (debris class). RF hyperparameters are held fixed at the CV
winner; only the feature set varies.

| Configuration | Features | F1 | IoU |
|---|---|---|---|
| RF — bands only | 7 | 0.77 | 0.63 |
| RF — indices only (NDVI, FDI) | 2 | 0.02 | 0.01 |
| RF — bands + indices | 9 | 0.81 | 0.69 |
| U-Net — bands + spatial context (5 seeds) | 6 (+conv) | 0.80 ± 0.06 | 0.67 ± 0.08 |

Reading: the raw bands carry most of the signal (0.77 F1 alone); NDVI+FDI add a
modest but real **+0.045 F1** on top; the indices *alone* are near-useless (they
discard absolute brightness and only sharpen a decision made from the bands).
Adding **spatial context** (RF → U-Net) contributes **nothing measurable** once
the seed spread is accounted for — the U-Net mean sits marginally *below* the RF
on both metrics, well inside ±1 SD. The window CNN tests this at two intermediate
receptive fields (16 and 32 px) rather than only at 256, and reaches the same
conclusion: see the context curve under *Custom CNN window classifier* below.

Note that a single-run U-Net figure would have reversed that conclusion: the
promoted-seed value of 0.88 F1 previously reported here is one draw from a
0.71–0.87 spread, selected by validation F1. The `U-Net` row above is the
five-seed mean; the row written by `ablation_features.py` into
`test/data/outputs/ablation_features.json` is still the single promoted
checkpoint, and should be read as one seed, not as the result.

## Custom CNN window classifier (Model 3)

```bash
python -m src.training.train_cnn --window 16          # single run
python -m src.training.sweep_cnn --window 16          # 5 seeds -> cnn_w16_seed_sweep.json
python -m src.training.sweep_cnn --window 32          # 5 seeds -> cnn_w32_seed_sweep.json
python -m src.validation.evaluate_cnn --ckpt test/data/model/cnn_w16.pt
pytest                                                # augmentation correctness tests
```

The model takes a `W x W` window of 7 bands (`RF_BANDS`, including the red-edge
B06 the FDI needs) and predicts the class of the window's **centre pixel**. One
example per annotated pixel; class 0 (nodata) emits none. That is what makes a
three-model table legitimate: the RF sees 1 pixel, this CNN sees `W`, the U-Net
sees 256, and **all three are scored on the same labelled test pixels**.
Varying `W` traces a context curve with the other two models as its endpoints.

Architecture: three conv blocks, then `Flatten -> Linear(128) -> Dropout ->
Linear(1)` (357k parameters at W=16, 1.14M at W=32). Flatten rather than global
pooling on purpose — global pooling is translation-invariant, which is exactly
wrong when the label belongs to one specific position in the window.

Training matches the U-Net's recipe so the comparison is about receptive field
and not about tuning effort: masked `BCEWithLogitsLoss` with
`pos_weight = min(raw, 20)` (raw is 220:1 here), gradient clipping at 1.0,
threshold 0.5, dihedral augmentation (rot90 + flips), early stopping and model
selection on **validation** F1 alone, 5 seeds, 80 epochs, patience 15.

Results (debris class, test split, 5 seeds, mean ± SD):

| Model | Context | Precision | Recall | F1 | IoU | AP |
|---|---|---|---|---|---|---|
| Random Forest | 1 px | 0.808 ± 0.006 | 0.828 ± 0.003 | **0.818 ± 0.003** | 0.692 ± 0.004 | — |
| CNN-16 | 16 px | 0.720 ± 0.037 | 0.915 ± 0.008 | **0.806 ± 0.022** | 0.675 ± 0.031 | 0.894 ± 0.016 |
| CNN-32 | 32 px | 0.768 ± 0.014 | 0.899 ± 0.022 | **0.828 ± 0.009** | 0.707 ± 0.014 | 0.890 ± 0.028 |
| U-Net (6-band) | 256 px | 0.714 ± 0.087 | 0.910 ± 0.021 | **0.798 ± 0.060** | 0.668 ± 0.083 | — |
| U-Net (7-band + aug) | 256 px | 0.787 ± 0.080 | 0.878 ± 0.041 | **0.826 ± 0.045** | 0.707 ± 0.065 | — |

Reading: **the curve is flat from 1 px to 256 px.** CNN-32 is nominally the
highest F1 of any model here, but it leads the RF by 0.010 with a seed spread of
±0.009 — about one SD, which this test split cannot resolve (see the 381-pixel
caveat above). The honest statement is that every context length from 1
to 256 pixels finishes level: the four band-matched models span 0.818, 0.806,
0.828 and 0.826 mean F1 — a range of 0.022 against seed spreads of ±0.003 to
±0.045. The paired bootstrap above covers all four models and agrees: no F1 or
IoU difference between any pair is resolvable, and what context buys is recall
at the cost of precision.

Both CNNs sit at high recall against lower precision, which is the
`pos_weight=20` operating point, not an accuracy result. Their threshold-free
**average precision of ~0.89** is the strongest ranking of any model measured so
far, against a random-ranking floor of 0.00196.

One confound remains. Runs are not bit-reproducible:
`cudnn.benchmark` is on and no deterministic-algorithm flag is set, so a seed
fixes the data order and initialisation but not the kernels. Re-running W=32
seed 0 at a larger epoch budget gave val F1 0.9099 against 0.9107 — the same
plateau, a different trajectory.

### Band-matched U-Net: 7 bands + dihedral augmentation

The original U-Net read the 6-band `DEFAULT_BANDS` set, so the CNN-vs-U-Net gap
mixed architecture with band availability: only the RF and the CNNs could see
B06, the red-edge band that makes FDI computable. That confound is now closed by
retraining the U-Net on the **RF's own 7 bands**, with dihedral augmentation
(the four rotations and the two flips, applied identically to image and mask):

```bash
python -m src.training.sweep_unet --bands rf --augment --epochs 80 --patience 15
python -m src.validation.evaluate_unet --ckpt test/data/model/unet_rf7_aug.pt
python -m src.validation.bootstrap --unet-ckpt test/data/model/unet_rf7_aug.pt
```

Recipes are named, not overwritten: `--bands/--augment` pick a tag (`rf7_aug`),
the checkpoint becomes `unet_rf7_aug.pt` and every result file carries the same
stem, so the 6-band records stay readable. The band list is written into the
checkpoint and read back by every consumer, which makes a band/model mismatch —
the one error that silently produces right-shaped output from the wrong spectra —
impossible rather than merely unlikely.

Over 5 seeds the recipe moves mean test F1 from 0.798 ± 0.060 to **0.826 ±
0.045**. The gain (0.028) is smaller than the spread, so it is not a resolvable
improvement; what did improve measurably is **precision**, 0.714 ± 0.087 →
0.787 ± 0.080, and the spread itself shrank by a quarter. All five seeds
early-stopped between epochs 21 and 60, comfortably inside the 80-epoch budget,
so this recipe is not budget-limited (unlike the CNN sweeps — see below).

**Selection picked the worst seed.** Validation F1 ranks seed 1 first (0.9266),
and seed 1 has the *lowest* test F1 of the five (0.7615, against 0.8978 for
seed 2, whose validation F1 was 0.9132). The promoted checkpoint is therefore a
pessimistic draw here, and the bootstrap run on it reports U-Net F1 0.762
[0.663, 0.844] — below both CNNs with CIs that exclude zero
(`bootstrap_ci_unet_rf7_aug.json`). That contrast is an artifact of which seed
validation happened to prefer, not a property of the architecture: at the
seed-mean level the U-Net is level with the CNNs. It is a clean demonstration
that **selection variance exceeds evaluation uncertainty** on this benchmark,
and the reason both must be quoted. The protocol is kept intact anyway — the
checkpoint is chosen on validation alone, and a post-hoc swap to the seed with
the better test score is exactly the leak the protocol exists to prevent.

### Epoch budget: a plateau is not convergence failure

`sweep_cnn.py` warns when a seed's best epoch lands within `patience` of the cap,
because early stopping never got the chance to fire and the budget, not
convergence, ended the run. Raising the cap from 40 to 80 epochs was worth
+0.049 F1 at W=16 and +0.075 at W=32, and cut W=32's seed spread from ±0.063 to
±0.009 — most of the early instability was undertrained seeds, not capacity.

The warning then fired again at 80, and that one was a false alarm. Validation F1
had flattened (mean 0.8896 over epochs 41–60 against 0.8940 over 61–80, with
±0.02 noise), and **on a plateau the argmax of a noisy series drifts late by
chance**, so the test would have fired at any budget while each re-run bought
only a luckier argmax. A 160-epoch probe confirmed it: W=32 seed 0 peaked at
epoch 63 and early-stopped well inside the budget. The guard now compares the
last `patience` epochs against the `patience` before them, scaled by the noise
over both, and only warns when a real climb clears its own noise.

Superseded results are kept, never overwritten: `cnn_w{16,32}_e40_seed_sweep.json`
(40-epoch budget) and `cnn_w32_probe_seed0_e160_seed_sweep.json` (the probe).

## References

- Kikaki et al. (2022). *MARIDA: A benchmark for Marine Debris detection from Sentinel-2 remote sensing data.* PLOS ONE.
  https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0262247
- MARIDA repository: https://github.com/marine-debris/marine-debris.github.io
