"""
Why is the context curve flat? What the four models get wrong, and whether they
get the *same* things wrong.

``bootstrap.py`` establishes that no pair of the four models differs resolvably,
and ``power_analysis.py`` establishes that the benchmark could not have resolved
the differences anyway. Neither says why there was so little to resolve. This
module looks at the errors themselves.

The central question is **error overlap**. If the Random Forest, the two window
CNNs and the U-Net make largely the same mistakes on the same pixels, then the
receptive field is not what determines which pixels are hard, and a flat curve
is the expected outcome rather than a surprising one: more context cannot rescue
a pixel whose spectrum is genuinely shared between two annotated classes.
Overlap is reported against the overlap that *independent* models with the same
error rates would produce, because "80% of errors shared" means nothing until
you know that independence would have predicted 15%.

Three further breakdowns, all on the same pixels the other modules score:

* **False positives by true MARIDA class.** A false positive is not just a
  mistake, it is a confusion with something specific. Reporting the rate per
  class -- what fraction of Sparse Sargassum, Foam or Wakes pixels each model
  calls debris -- says which classes the decision boundary actually runs
  through, and whether the answer changes with context.
* **Recall by slick size.** Debris occurs in contiguous slicks of very
  different sizes. If recall is high on large slicks and poor on isolated
  pixels, the models are finding the phenomenon and missing its edges, which is
  a different claim from missing debris as such.
* **Per-scene F1.** MARIDA's test split is 359 patches over a few dozen scenes.
  If a handful of scenes dominate the error count, the headline metrics describe
  those scenes more than they describe the task.

The pixel table is cached, so every breakdown after the first is free and needs
neither a GPU nor the checkpoints.

Run from the repository root:
    python -m src.validation.error_analysis
    python -m src.validation.error_analysis --top-patches 20
    python -m src.validation.error_analysis --unet-ckpt test/data/model/unet_rf7_aug.pt
"""

import argparse
import json
import os
from itertools import combinations

import numpy as np
import torch

from src.data.dataset_loader import RF_BANDS, load_patch
from src.data.patch_dataset import MaridaSegmentationDataset
from src.features.spectral_indices import extract_features_from_patch
from src.models.random_forest import load_model as load_rf
from src.models.unet import load_checkpoint as load_unet
from src.models.unet import resolve_bands
from src.validation.bootstrap import (DEFAULT_CNN_CKPTS, MODEL_LABELS,
                                      MODEL_ORDER, OUTPUT_DIR, PATCHES_ROOT,
                                      SPLITS_DIR, UNET_PATH, cnn_patch_probs,
                                      load_window_cnns, metrics_from_counts)

# MARIDA's own taxonomy. Class 1 is the positive class; 0 is nodata and never
# reaches a metric. Spelled out here because a false-positive table keyed by
# integer tells the reader nothing.
CLASS_NAMES = {
    1: "Marine Debris", 2: "Dense Sargassum", 3: "Sparse Sargassum",
    4: "Natural Organic Material", 5: "Ship", 6: "Clouds", 7: "Marine Water",
    8: "Sediment-Laden Water", 9: "Foam", 10: "Turbid Water",
    11: "Shallow Water", 12: "Waves", 13: "Cloud Shadows", 14: "Wakes",
    15: "Mixed Water",
}

# Debris pixels per patch. The bins separate "a few stray pixels" from "a slick
# you could see by eye", which is the distinction that matters for whether a
# miss is a real failure or an edge effect.
SLICK_BINS = [(1, 5), (6, 20), (21, 50), (51, 10 ** 9)]


@torch.no_grad()
def collect_pixel_table(threshold: float = 0.5, device: str | None = None,
                        cnn_ckpts: list[str] | None = None,
                        unet_ckpt: str = UNET_PATH):
    """
    One row per annotated test pixel: true class, per-model prediction, patch.

    Deliberately parallel to :func:`bootstrap.collect_patch_counts` -- same
    dataset, same ``valid`` mask, same row-major ``np.nonzero`` ordering -- but
    it keeps the *raw* MARIDA class instead of collapsing it to a binary target,
    which is what makes a confusion breakdown possible.

    The raw class mask is read separately from the dataset's own target, so the
    two could in principle drift (an augmented dataset would do it immediately).
    They are asserted equal per patch rather than trusted.

    Returns:
        A dict of flat arrays plus ``patch_ids``: ``true_class`` (uint8),
        ``patch_index`` (int32) and one ``pred_{model}`` bool array per model.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    clf, scaler = load_rf(os.path.join("test/data/model", "rf_baseline"))
    model, mean, std = load_unet(unet_ckpt, device=device)
    model.eval()
    unet_bands = resolve_bands(unet_ckpt, model)
    cnns = load_window_cnns(cnn_ckpts or [], device)

    ds = MaridaSegmentationDataset(
        PATCHES_ROOT, os.path.join(SPLITS_DIR, "test_X.txt"),
        bands=unet_bands, mean=mean, std=std,
    )
    names = ["rf", "unet"] + list(cnns)
    print(f"Device: {device} | patches: {len(ds)} | threshold: {threshold} | "
          f"models: {names}")

    true_class, patch_index = [], []
    preds: dict[str, list] = {n: [] for n in names}

    for i in range(len(ds)):
        img, target, valid = ds[i]
        mask = valid.numpy() > 0
        rows, cols = np.nonzero(mask)

        label = load_patch(PATCHES_ROOT, ds.patch_ids[i], bands=["B02"])[1]
        assert label.shape == mask.shape, ds.patch_ids[i]
        assert np.array_equal((label == 1)[mask], target.numpy()[mask] > 0.5), \
            (f"raw class mask and dataset target disagree on {ds.patch_ids[i]}; "
             f"is augmentation enabled on the test split?")

        true_class.append(label[mask].astype(np.uint8))
        patch_index.append(np.full(int(mask.sum()), i, dtype=np.int32))

        band_cache: dict[tuple, np.ndarray] = {}

        def bands_for(names_: list[str]) -> np.ndarray:
            key = tuple(names_)
            if key not in band_cache:
                band_cache[key] = load_patch(
                    PATCHES_ROOT, ds.patch_ids[i], bands=list(names_))[0]
            return band_cache[key]

        logits = model(img.unsqueeze(0).to(device))
        prob = torch.sigmoid(logits.squeeze().float()).cpu().numpy()
        preds["unet"].append(prob[mask] >= threshold)

        feats = extract_features_from_patch(bands_for(RF_BANDS))[mask.reshape(-1)]
        preds["rf"].append(clf.predict(scaler.transform(feats)).astype(bool))

        for name, spec in cnns.items():
            cnn_prob = cnn_patch_probs(
                spec, bands_for(spec["bands"]), rows, cols, device)
            preds[name].append(cnn_prob >= threshold)

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(ds)} patches")

    table = {"true_class": np.concatenate(true_class),
             "patch_index": np.concatenate(patch_index)}
    for name in names:
        table[f"pred_{name}"] = np.concatenate(preds[name])
    return table, list(ds.patch_ids)


def false_positives_by_class(table: dict, models: list[str]) -> dict:
    """
    Per model, how many pixels of each true class were called debris.

    The rate matters more than the count: Marine Water contributes most of the
    annotated pixels, so it will top a raw false-positive tally even if the
    models almost never confuse it. Dividing by the class's own pixel count asks
    the useful question -- given a Foam pixel, how often is it called debris?
    """
    cls = table["true_class"]
    totals = {m: int((table[f"pred_{m}"] & (cls != 1) & (cls != 0)).sum())
              for m in models}
    out = {"class_pixel_counts": {}, "by_model": {m: {} for m in models},
           "total_false_positives": totals}
    for c in sorted(set(cls.tolist())):
        if c == 1:
            continue
        n_c = int((cls == c).sum())
        out["class_pixel_counts"][int(c)] = n_c
        for m in models:
            fp = int((table[f"pred_{m}"] & (cls == c)).sum())
            out["by_model"][m][int(c)] = {
                "false_positives": fp,
                "rate": fp / n_c if n_c else 0.0,
                # Share of this model's whole false-positive budget. The rate
                # says how dangerous a class is per pixel; this says how much
                # of the damage it actually does, which is what decides whether
                # a confusion is worth writing about.
                "share_of_model_fp": fp / totals[m] if totals[m] else 0.0,
            }
    return out


def recall_by_slick_size(table: dict, models: list[str]) -> dict:
    """
    Debris recall split by how many debris pixels the patch contains.

    A model that scores well only on large slicks is doing something different
    from one that scores well everywhere, and the headline recall cannot tell
    them apart.
    """
    is_debris = table["true_class"] == 1
    patch = table["patch_index"]
    per_patch = np.bincount(patch[is_debris],
                            minlength=int(patch.max()) + 1)
    size_of_pixel = per_patch[patch]

    out = {}
    for lo, hi in SLICK_BINS:
        sel = is_debris & (size_of_pixel >= lo) & (size_of_pixel <= hi)
        key = f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+"
        entry = {"debris_pixels": int(sel.sum()),
                 "patches": int(len(set(patch[sel].tolist())))}
        for m in models:
            hit = int((table[f"pred_{m}"] & sel).sum())
            entry[m] = {"recall": hit / int(sel.sum()) if sel.any() else None}
        out[key] = entry
    return out


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else 0.0


def error_overlap(table: dict, models: list[str]) -> dict:
    """
    Do the models fail on the same pixels, and more than chance would give?

    For each pair, the Jaccard index of their false-positive sets and of their
    false-negative sets, each beside the value independent models with the same
    marginal error rates would produce. For two independent error sets of rates
    p and q over the same n pixels, E[|A and B|]/E[|A or B|] = pq/(p+q-pq), so
    the ratio of observed to independent Jaccard is the factor by which the
    models' errors are coupled.

    This is the module's headline, and it has to be read on both scales at
    once. A coupling factor far above 1 says there is shared structure -- some
    pixels are hard for everything. A *small* absolute Jaccard at the same time
    says most errors are still model-specific. On MARIDA both hold, which is
    why the curve is flat for a less obvious reason than "all models fail
    alike": context changes which pixels are wrong without changing how many.
    """
    cls = table["true_class"]
    is_debris = cls == 1
    neg = (cls != 1) & (cls != 0)

    sets = {}
    for m in models:
        p = table[f"pred_{m}"]
        sets[m] = {"fp": p & neg, "fn": (~p) & is_debris}

    out = {"pairwise": {}, "shared_by_all": {}}
    for kind, pool in (("fp", neg), ("fn", is_debris)):
        n_pool = int(pool.sum())
        for a, b in combinations(models, 2):
            sa, sb = sets[a][kind], sets[b][kind]
            # An empty pool (no debris pixels at all, or no negatives) has no
            # error rate to speak of. It cannot happen on the full test split,
            # but it does on a single scene or a filtered subset, and a
            # ZeroDivisionError there would be an unhelpful way to find out.
            pa = int(sa.sum()) / n_pool if n_pool else 0.0
            pb = int(sb.sum()) / n_pool if n_pool else 0.0
            indep = (pa * pb) / (pa + pb - pa * pb) if (pa + pb) > 0 else 0.0
            obs = _jaccard(sa, sb)
            out["pairwise"].setdefault(f"{a}|{b}", {})[kind] = {
                "jaccard": obs,
                "jaccard_if_independent": indep,
                "coupling_factor": obs / indep if indep > 0 else None,
                "n_a": int(sa.sum()), "n_b": int(sb.sum()),
                "n_both": int((sa & sb).sum()),
            }

        allm = np.ones_like(pool)
        anym = np.zeros_like(pool)
        for m in models:
            allm &= sets[m][kind]
            anym |= sets[m][kind]
        out["shared_by_all"][kind] = {
            "n_all_models": int(allm.sum()),
            "n_any_model": int(anym.sum()),
            "fraction_of_union": int(allm.sum()) / int(anym.sum()) if anym.any() else 0.0,
            "per_model_fraction_shared": {
                m: (int((sets[m][kind] & allm).sum()) / int(sets[m][kind].sum())
                    if sets[m][kind].any() else None)
                for m in models
            },
        }
    return out


def per_scene(table: dict, patch_ids: list[str], models: list[str]) -> dict:
    """
    Debris F1 per scene, and the scenes that contribute the most errors.

    A MARIDA patch id is ``<date>_<tile>_<crop>``, so the scene is everything
    before the final underscore. Patches from one scene share an acquisition,
    an atmosphere and usually a slick, which is exactly why the bootstrap
    resamples patches: this table shows how much of the error budget any one
    scene owns.
    """
    scenes = np.array([pid.rsplit("_", 1)[0] for pid in patch_ids])
    scene_of_pixel = scenes[table["patch_index"]]
    cls = table["true_class"]

    out = {}
    for scene in sorted(set(scenes.tolist())):
        sel = scene_of_pixel == scene
        y = (cls[sel] == 1)
        entry = {"pixels": int(sel.sum()), "debris_pixels": int(y.sum()),
                 "patches": int((scenes == scene).sum())}
        for m in models:
            p = table[f"pred_{m}"][sel]
            tp = int((p & y).sum())
            fp = int((p & ~y).sum())
            fn = int((~p & y).sum())
            met = metrics_from_counts(tp, fp, fn)
            entry[m] = {"tp": tp, "fp": fp, "fn": fn,
                        "f1": float(met["f1"]), "recall": float(met["recall"])}
        out[scene] = entry
    return out


def worst_patches(table: dict, patch_ids: list[str], models: list[str],
                  top: int = 10) -> dict:
    """
    The patches contributing the most false positives and the most misses.

    Ranked on the total over all models, so the list is the same for every
    model and can carry a figure: these are the patches to show when asked what
    the models actually get wrong.
    """
    cls = table["true_class"]
    n = len(patch_ids)
    fp_tot = np.zeros(n, dtype=np.int64)
    fn_tot = np.zeros(n, dtype=np.int64)
    for m in models:
        p = table[f"pred_{m}"]
        fp_tot += np.bincount(table["patch_index"][p & (cls != 1)], minlength=n)
        fn_tot += np.bincount(table["patch_index"][~p & (cls == 1)], minlength=n)

    debris = np.bincount(table["patch_index"][cls == 1], minlength=n)

    def rank(arr):
        order = np.argsort(-arr)[:top]
        return [{"patch_id": patch_ids[i], "total_over_models": int(arr[i]),
                 "debris_pixels": int(debris[i])}
                for i in order if arr[i] > 0]

    return {"most_false_positives": rank(fp_tot), "most_misses": rank(fn_tot)}


def _print_report(res: dict, models: list[str]) -> None:
    labels = [MODEL_LABELS.get(m, m) for m in models]

    counts = res["false_positives_by_class"]["class_pixel_counts"]
    by_model = res["false_positives_by_class"]["by_model"]
    totals = res["false_positives_by_class"]["total_false_positives"]

    def worst_first(k):
        return -max(by_model[m][k]["rate"] for m in models)

    print("\n=== false-positive RATE within each true MARIDA class ===\n")
    head = f"{'true class':>26} | {'pixels':>8} | " + " | ".join(f"{l[:14]:>14}" for l in labels)
    print(head)
    print("-" * len(head))
    for c in sorted(counts, key=worst_first):
        name = f"{c} {CLASS_NAMES.get(int(c), '?')}"
        cells = " | ".join(f"{by_model[m][c]['rate']:>13.2%}" for m in models)
        print(f"{name:>26} | {counts[c]:>8,} | {cells}")

    print("\n=== SHARE of each model's false-positive budget ===\n")
    print(f"{'total false positives':>26} | {'':>8} | " +
          " | ".join(f"{totals[m]:>14,}" for m in models))
    print("-" * len(head))
    for c in sorted(counts, key=lambda k: -max(
            by_model[m][k]["share_of_model_fp"] for m in models)):
        if max(by_model[m][c]["share_of_model_fp"] for m in models) < 0.01:
            continue
        name = f"{c} {CLASS_NAMES.get(int(c), '?')}"
        cells = " | ".join(f"{by_model[m][c]['share_of_model_fp']:>13.1%}"
                           for m in models)
        print(f"{name:>26} | {counts[c]:>8,} | {cells}")

    print("\n=== debris recall by slick size (debris pixels in the patch) ===\n")
    head = f"{'slick size':>12} | {'px':>7} | {'patches':>7} | " + " | ".join(f"{l[:14]:>14}" for l in labels)
    print(head)
    print("-" * len(head))
    for key, entry in res["recall_by_slick_size"].items():
        cells = " | ".join(
            f"{entry[m]['recall']:>13.1%}" if entry[m]["recall"] is not None
            else f"{'-':>14}" for m in models)
        print(f"{key:>12} | {entry['debris_pixels']:>7,} | "
              f"{entry['patches']:>7} | {cells}")

    print("\n=== do the models fail on the same pixels? ===\n")
    head = (f"{'pair':>22} | {'kind':>4} | {'J obs':>6} | {'J indep':>7} | "
            f"{'coupling':>8}")
    print(head)
    print("-" * len(head))
    for pair, kinds in res["error_overlap"]["pairwise"].items():
        a, b = pair.split("|")
        label = f"{a} vs {b}"
        for kind in ("fp", "fn"):
            d = kinds[kind]
            cf = d["coupling_factor"]
            print(f"{label:>22} | {kind:>4} | {d['jaccard']:>6.3f} | "
                  f"{d['jaccard_if_independent']:>7.3f} | "
                  f"{(f'{cf:.1f}x' if cf else '-'):>8}")
            label = ""

    for kind, title in (("fp", "false positives"), ("fn", "missed debris")):
        s = res["error_overlap"]["shared_by_all"][kind]
        print(f"\n  {title}: {s['n_all_models']:,} of {s['n_any_model']:,} "
              f"pixels are wrong for ALL {len(models)} models "
              f"({s['fraction_of_union']:.1%} of the union)")
        for m in models:
            frac = s["per_model_fraction_shared"][m]
            if frac is not None:
                print(f"    {MODEL_LABELS.get(m, m):>22}: {frac:>6.1%} of its "
                      f"own {kind} are shared by every model")

    print("\n=== scenes owning the most errors (top 8 by total FP+FN) ===\n")
    scenes = res["per_scene"]
    def burden(s):
        return sum(scenes[s][m]["fp"] + scenes[s][m]["fn"] for m in models)
    head = f"{'scene':>26} | {'patches':>7} | {'debris':>7} | " + " | ".join(f"{l[:14]:>14}" for l in labels)
    print(head)
    print("-" * len(head))
    for s in sorted(scenes, key=burden, reverse=True)[:8]:
        cells = " | ".join(f"{scenes[s][m]['f1']:>13.3f}" for m in models)
        print(f"{s[:26]:>26} | {scenes[s]['patches']:>7} | "
              f"{scenes[s]['debris_pixels']:>7,} | {cells}")

    print("\n=== patches to look at ===\n")
    for key, title in (("most_false_positives", "most false positives"),
                       ("most_misses", "most missed debris")):
        print(f"  {title}:")
        for row in res["worst_patches"][key][:5]:
            print(f"    {row['patch_id']:<28} {row['total_over_models']:>6,} "
                  f"over all models  ({row['debris_pixels']} debris px)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cnn-ckpt", nargs="*", default=DEFAULT_CNN_CKPTS)
    parser.add_argument("--unet-ckpt", default=UNET_PATH)
    parser.add_argument("--table", default=os.path.join(OUTPUT_DIR, "pixel_table.npz"),
                        help="cache of the per-pixel table; loaded if present.")
    parser.add_argument("--retable", action="store_true",
                        help="ignore the cache and re-score every model.")
    parser.add_argument("--top-patches", type=int, default=10)
    parser.add_argument("--out", default=os.path.join(OUTPUT_DIR, "error_analysis.json"))
    args = parser.parse_args()

    cnn_ckpts = [c for c in args.cnn_ckpt if c]
    if os.path.exists(args.table) and not args.retable:
        blob = np.load(args.table, allow_pickle=False)
        table = {k: blob[k] for k in blob.files if k != "patch_ids"}
        patch_ids = [str(p) for p in blob["patch_ids"]]
        print(f"Loaded cached pixel table ({len(table['true_class']):,} pixels, "
              f"{len(patch_ids)} patches) from {args.table}")
    else:
        table, patch_ids = collect_pixel_table(
            threshold=args.threshold, cnn_ckpts=cnn_ckpts,
            unet_ckpt=args.unet_ckpt)
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        np.savez(args.table, patch_ids=np.array(patch_ids), **table)
        print(f"Cached pixel table to {args.table}")

    models = [m for m in MODEL_ORDER if f"pred_{m}" in table]
    cls = table["true_class"]

    res = {
        "false_positives_by_class": false_positives_by_class(table, models),
        "recall_by_slick_size": recall_by_slick_size(table, models),
        "error_overlap": error_overlap(table, models),
        "per_scene": per_scene(table, patch_ids, models),
        "worst_patches": worst_patches(table, patch_ids, models, args.top_patches),
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "n_pixels": int(len(cls)),
        "n_debris_pixels": int((cls == 1).sum()),
        "n_patches": len(patch_ids),
        "n_scenes": len({p.rsplit("_", 1)[0] for p in patch_ids}),
        "threshold": args.threshold,
        "models": models,
        "unet_checkpoint": args.unet_ckpt,
        "cnn_checkpoints": cnn_ckpts,
        "note": "Promoted checkpoints, same annotated test pixels as "
                "bootstrap.py and power_analysis.py.",
    }

    _print_report(res, models)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nError analysis saved to: {args.out}")


if __name__ == "__main__":
    main()
