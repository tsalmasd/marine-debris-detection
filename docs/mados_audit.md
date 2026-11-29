# MADOS: audited, not adopted

**Date:** 2026-11-29 · **Verdict:** cite it, do not retrain on it.

MADOS (Marine Debris and Oil Spill; Kikaki et al., *ISPRS J. Photogramm. Remote
Sens.* 2024) is MARIDA's successor benchmark from the same group, and the obvious
question is whether this thesis should move onto it. It should not, and the
reason is not that it is a weaker dataset — it is a better one — but that its
annotation budget does not change the measurement this thesis is making. Two
findings came out of the audit, one about the dataset's distribution and one
about statistical power.

## 1. The distributed 10 m class masks are not the annotation

The copy in `data/MADOS/` (2,803 crops of 240×240, 174 scenes, splits
1,433/642/728 crops over 96/36/42 **scene-disjoint** scenes) contains class
masks at both 10 m and 20 m. The 10 m masks label **99.744%** of all pixels,
which contradicts the authors' own description of the task as using "sparse
annotations". Taking them at face value would put 35,290 debris pixels in the
test split and imply a ~90× improvement on MARIDA's 381.

They are not the ground truth. The official repository
([`gkakogeorgiou/mados`](https://github.com/gkakogeorgiou/mados)) ships the
dataset's pixel-level class distribution in `utils/dataset.py`, used to build
the loss weights, which gives an independent fingerprint to test against:

| Class | Dense `10/cl` as distributed | Official `class_distr` |
|---|---|---|
| 7 Marine Water | 80.07% | 34.78% |
| 10 Turbid Water | 10.43% | 11.69% |
| 2 Dense Sargassum | 3.47% | 0.24% |
| 15 Sea snot | 1.18% | 0.96% |
| 6 Oil Spill | 0.99% | **18.45%** |
| 8 Sediment-Laden Water | 0.80% | **20.64%** |
| 1 Marine Debris | 0.098% | 0.336% |

Nothing matches. The masks also contain **182,314 pixels of value 16**, which no
source documents — the Zenodo mapping lists 0–15, `utils/assets.py` lists 1–15,
and the models are built with `output_channels=15`. Under the official code's
`self.y = self.y - 1` shift a raw 16 becomes 15, out of range.

**Masking by non-zero confidence recovers the real annotation.** `conf != 0` on
the 10 m grid leaves 1,544,187 pixels = 0.956% density, matching the published
"approximately 1.5M annotated pixels" almost exactly, and the train-split class
distribution then agrees with `class_distr` on 12 of 15 classes — Marine Debris
at **1.02×** (0.343% measured against 0.336% official). The `20/cl` masks are an
aggregated version of the same annotation (408,284 px, 1.012% density).

Three classes still disagree after confidence filtering: Dense Sargassum 0.01×,
Sea snot 3.46×, Waves & Wakes 0.21×. That pattern suggests a class redefinition
between dataset versions. It does not affect Marine Debris, but those three
classes should not be trusted without checking the version.

### Documented semantics, for the record

- `cl`: 0 = Non-annotated, 1–15 = classes. **1 = Marine Debris**, 6 = Oil Spill,
  7 = Marine Water, 15 = Sea snot.
- Official code reads **only** `10/*_cl_*`, shifts labels by −1, then uses
  `CrossEntropyLoss(ignore_index=-1)` and `mask = target != -1` for metrics — so
  value 0 is excluded from loss and evaluation, the same convention as this
  repository's `valid` mask.
- `conf`: 1 High, 2 Moderate, 3 Low. `rep`: 1 Very close, 2 Away, 3 No. The
  official training and evaluation code never reads either; only the
  random-forest extraction path filters, and only on `class > 0`.

### Reproducing the measurement

```python
import collections, glob, os, numpy as np, rasterio
hist = collections.Counter()
for p in glob.glob('data/MADOS/Scene_*/10/*_cl_*.tif'):
    with rasterio.open(p) as s: cl = s.read(1)
    with rasterio.open(p.replace('_cl_', '_conf_')) as s: conf = s.read(1)
    hist.update(dict(zip(*[x.tolist() for x in np.unique(cl[conf != 0], return_counts=True)])))
# -> 1,544,187 annotated pixels; class 1 at 0.331% of them
```

**Provenance caveat.** This establishes that the copy in `data/MADOS/` has
densified 10 m masks. It does not establish that the Zenodo archive ships them
that way — there is no README or manifest in the copy. Before putting the claim
in writing, pull one scene fresh from
[Zenodo 10664073](https://zenodo.org/records/10664073) and confirm. The
recommendation below is unaffected either way, because `conf != 0` is the
correct annotation in both cases.

## 2. The extra annotation would not resolve the context curve

Correctly read, MADOS offers **2.7×** MARIDA's test-split debris pixels:

| | train | val | test |
|---|---|---|---|
| MADOS `10/cl` ∧ `conf != 0` | 2,704 | 1,359 | **1,046** |
| MADOS `20/cl` (aggregated) | 1,700 | 806 | 631 |
| MADOS dense `10/cl` — *not ground truth* | 76,375 | 45,328 | 35,290 |
| MARIDA (this thesis) | 1,943 | 1,075 | **381** |

`src/validation/power_analysis.py` turns that into a decision. On MARIDA's 359
test patches the mean paired MDE at 80% power is **0.082 F1**, against a
seed-mean spread between the four models of **0.023**. Resolving 0.023 needs
**12.9×** the test patches (~4,600). Extrapolating along the measured scaling
exponent (−0.506, against a theoretical −0.5) to MADOS's 728 test patches brings
the MDE to **0.057** — still 2.5× the effect being chased.

Against that, the porting cost is not small:

- **Two wavelength naming schemes.** Band files are named by central wavelength
  and S2A/S2B differ: 1,206 crops use `559/739/780/864/1610/2186`, 1,597 use
  `560/740/783/865/1614/2202`. A hardcoded filename pattern silently drops 43%
  or 57% of the dataset. With an alias table all seven `RF_BANDS` are present
  for all 2,803 crops.
- **Mixed resolution.** `10/` holds B02, B03, B04, B08 at 240×240; `20/` holds
  B05, B06, B07, B8A, B11, B12 at 120×120; `60/` holds B01. B06 — the FDI band —
  is one of the 20 m ones. MARIDA ships one pre-resampled stack, so `load_patch`
  would need an explicit 20→10 m step.
- **L2R, not L1C.** Bands are `rhorc_*`, ACOLITE Rayleigh-corrected reflectance.
  Normalisation statistics and absolute FDI/NDVI values do not transfer, and no
  existing checkpoint can be applied directly — all four models retrain from
  scratch.
- **No geotransform** on several crops (`res (1.0, 1.0)`, `crs None`), so the
  QGIS export path needs rework.
- Dense-mask imbalance is ~1,184:1 on test against MARIDA's 510:1, so
  `pos_weight = min(raw, 20)` would need revisiting.

## Decision

Keep MARIDA as the evaluation benchmark. Report this audit and the power
analysis as results: the limitation is a property of the annotation budget
available in Sentinel-2 marine-debris benchmarks generally, not of MARIDA
specifically, and MADOS is documented here as the natural next experiment rather
than a missed opportunity.

If a MADOS result is wanted anyway, the bounded version is to train **only the
Random Forest** (no GPU) on the `conf != 0` debris-vs-rest task and report one
row — does the 1-pixel baseline transfer to an independently annotated
benchmark? Most of the cost is the loader, which any MADOS work needs.
