"""
Decision-threshold selection for the binary debris segmentation models.

The U-Net emits a per-pixel debris *probability*; a hard label only appears once
that probability is compared against a threshold. Both evaluation entrypoints use
a hardcoded 0.5 (``evaluate_unet.collect_flat_predictions``).

Why 0.5 is the wrong cut here — note this is *not* because the classes are
imbalanced. For a calibrated posterior under symmetric 0-1 loss, 0.5 is
Bayes-optimal at any prevalence; imbalance alone does not move it. The two real
reasons are:

  1. ``pos_weight`` (BCE) and the Dice term deliberately de-calibrate the output,
     so ``sigmoid(logit)`` is not a posterior probability at all; and
  2. the reported objective is F1 / IoU, not 0-1 loss, and the F1-optimal cut is
     generally not 0.5 even for a perfectly calibrated model.

Methodology — selection must happen on the **validation** split and the chosen
value must be frozen before the test split is touched. Picking the threshold that
maximises a test metric is test-set leakage.

Note the cost this adds, and state it in the write-up: validation is *already*
load-bearing for early stopping (``train_unet.py:150``) and cross-seed checkpoint
promotion (``sweep_unet.py:97-99``). Adding threshold selection makes it a third
use. That does not contaminate test, but it does mean the validation metrics *at
the tuned threshold* are not a generalisation estimate and must never be reported
as one. Only the frozen-threshold test metrics are quotable.

Run from the repository root:
    # select on val, freeze, and report the frozen cut on test
    python -m src.validation.threshold --model unet --apply-to-test
    python -m src.validation.threshold --model rf
    python -m src.validation.threshold --model cnn --checkpoint test/data/model/cnn_w32.pt

    # highest precision subject to a recall floor, instead of max IoU
    python -m src.validation.threshold --criterion recall_constrained --min-recall 0.92

    # inspect only; selecting here would be leakage, and the CLI refuses to
    python -m src.validation.threshold --split test

Outcome (2026-12-20): the selected cuts are 0.46 (RF), 0.23 (U-Net) and 0.56
(both window CNNs), and they move test F1 by -0.0055 to +0.0072 -- an order of
magnitude below the 0.082 minimum detectable difference, with inconsistent sign.
0.5 stays the headline for every model; see the README section.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.validation.metrics import compute_binary_metrics

PATCHES_ROOT = "data/raw/patches"
SPLITS_DIR = "data/raw/splits"
MODEL_DIR = "test/data/model"
VAL_OUTPUT_DIR = "test/data/val"
MODEL_PATH = os.path.join(MODEL_DIR, "unet_baseline.pt")

# Candidate cuts. ``linspace`` rather than ``arange``: arange accumulates
# floating-point drift over 99 steps.
DEFAULT_THRESHOLDS = np.linspace(0.01, 0.99, 99)


@torch.no_grad()
def collect_flat_probabilities(
    model,
    loader: DataLoader,
    device: str,
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run the model over a loader and return flat (y_true, y_prob) over valid pixels.

    The probability twin of ``evaluate_unet.collect_flat_predictions`` -- identical
    masking semantics, but it stops short of thresholding so one forward pass can
    be reused across an entire threshold sweep.

    ``use_amp`` defaults to **False**, matching the training default
    (``train_unet.py`` ``--amp`` is opt-in because mixed precision with the large
    ``pos_weight`` is numerically unstable).

    ``evaluate_unet.collect_flat_predictions`` autocasts on any CUDA device, which
    raised the concern that a threshold chosen here would not reproduce there.
    That was measured and is not the case: running the test split under fp16
    autocast and under fp32 produces identical metrics (P 0.7134, R 0.8950,
    TP 341, FP 137 in both). A threshold selected here reproduces exactly in
    ``evaluate_unet``. See the note on evaluation precision in NEXT_STEPS.md.

    Returns:
        (y_true, y_prob) as 1-D arrays over labelled (non-nodata) pixels only.
    """
    model.eval()
    ys, ps = [], []
    for img, target, valid in loader:
        img = img.to(device, non_blocking=True)
        with torch.autocast(device_type=device.split(":")[0], enabled=use_amp):
            logits = model(img)
        prob = torch.sigmoid(logits.squeeze(1).float()).cpu().numpy()  # (N,H,W)
        target = target.numpy().astype(np.uint8)
        valid = valid.numpy() > 0
        for b in range(prob.shape[0]):
            m = valid[b]
            ys.append(target[b][m])
            ps.append(prob[b][m])
    return np.concatenate(ys), np.concatenate(ps)


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> list[dict]:
    """
    Evaluate the debris-class metrics at every candidate threshold.

    Args:
        y_true: 1-D binary ground truth over valid pixels.
        y_prob: 1-D debris probabilities, same length as ``y_true``.
        thresholds: candidate cuts; defaults to :data:`DEFAULT_THRESHOLDS`.

    Returns:
        One dict per threshold: ``{threshold, precision, recall, f1, iou,
        accuracy, tp, fp, fn, tn}``, in ascending threshold order.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(np.uint8)
        row = {"threshold": float(t), **compute_binary_metrics(y_true, y_pred)}
        pred_pos, true_pos = y_pred == 1, y_true == 1
        row["tp"] = int((pred_pos & true_pos).sum())
        row["fp"] = int((pred_pos & ~true_pos).sum())
        row["fn"] = int((~pred_pos & true_pos).sum())
        row["tn"] = int((~pred_pos & ~true_pos).sum())
        rows.append(row)
    return rows


def _plateau_pick(rows: list[dict], key: str) -> tuple[int, int]:
    """
    Index of the chosen row among those tied at the maximum of ``key``, plus the
    width of the plateau it sits in.

    Ties are not a formality here. The sweep scores 99 cuts against a validation
    split holding ~1,075 debris pixels, so adjacent cuts routinely produce the
    *identical* confusion matrix -- no pixel's probability falls between them --
    and the metric is flat over a run of thresholds. Which cut comes back from
    such a run is a real choice: the test split populates those gaps differently,
    so a cut at the edge of a validation plateau can land on the wrong side of
    the step, while one in the middle has the most room before behaviour changes.

    This therefore returns the MIDPOINT of the longest contiguous tied run -- the
    lower-middle element when the run is even-length, so the result is
    deterministic. A non-contiguous tie (possible: neither IoU nor precision is
    guaranteed unimodal) resolves to the longest run, and to the lowest-threshold
    run when two are equally long.
    """
    scores = [r[key] for r in rows]
    best = max(scores)
    tied = [i for i, s in enumerate(scores) if s == best]

    runs: list[list[int]] = []
    run = [tied[0]]
    for i in tied[1:]:
        if i == run[-1] + 1:
            run.append(i)
        else:
            runs.append(run)
            run = [i]
    runs.append(run)

    longest = max(runs, key=len)  # first longest => lowest thresholds
    return longest[(len(longest) - 1) // 2], len(longest)


def select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
    criterion: str = "max_iou",
    min_recall: float | None = None,
) -> tuple[float, dict]:
    """
    Choose the operating threshold from a validation-split sweep.

    :func:`sweep_thresholds` scores every candidate; this decides which row wins.
    That is a domain judgment about the relative cost of a missed debris pixel
    versus a false alarm, so the criterion is an explicit argument rather than a
    silent default, and both supported values are defensible:

      - ``"max_iou"`` -- the conventional default; treats a false negative and a
        false positive as equally costly.

        This is the *same* choice as "max F1": at a fixed threshold
        ``F1 = 2*IoU/(1 + IoU)``, which is strictly increasing in IoU, so both
        criteria select the identical row. There is deliberately no ``"max_f1"``
        option; offering it would present one option as two.

      - ``"recall_constrained"`` -- highest precision subject to
        ``recall >= min_recall``. The honest choice if the downstream use is
        tasking cleanup vessels or flagging scenes for an analyst, where a missed
        slick costs more than a false alarm someone dismisses in seconds.
        ``min_recall`` is required and has no default: an unargued constraint is
        exactly the implicit choice this function exists to avoid.

    Ties are resolved by :func:`_plateau_pick` -- the midpoint of the longest
    flat run, not its first row. Read that docstring before trusting a selected
    value; on a split this small the plateaux are wide.

    This function cannot tell which split it was handed: it sees only arrays.
    Selecting on test is leakage, and the guard against it lives in the CLI
    (``main`` refuses to select under ``--split test``), not here. A caller
    wiring this into something else owns that discipline.

    Args:
        y_true: 1-D binary ground truth over valid pixels.
        y_prob: 1-D debris probabilities, same length as ``y_true``.
        thresholds: candidate cuts; defaults to :data:`DEFAULT_THRESHOLDS`.
        criterion: ``"max_iou"`` or ``"recall_constrained"``.
        min_recall: required floor for ``"recall_constrained"``; rejected for
            ``"max_iou"``, where it would silently do nothing.

    Returns:
        ``(threshold, row)`` -- the chosen cut and a copy of its metrics dict.

    Raises:
        ValueError: unknown criterion, ``min_recall`` missing or misapplied, or
            no candidate cut reaches the required recall.
    """
    rows = sweep_thresholds(y_true, y_prob, thresholds=thresholds)

    if criterion == "max_iou":
        if min_recall is not None:
            raise ValueError(
                "min_recall is meaningless for criterion='max_iou' and would be "
                "silently ignored; pass criterion='recall_constrained' to apply it."
            )
        candidates, key = rows, "iou"

    elif criterion == "recall_constrained":
        if min_recall is None:
            raise ValueError(
                "criterion='recall_constrained' requires an explicit min_recall. "
                "It is a cost judgment and has no defensible default."
            )
        candidates = [r for r in rows if r["recall"] >= min_recall]
        if not candidates:
            reachable = max(r["recall"] for r in rows)
            raise ValueError(
                f"no candidate cut reaches recall >= {min_recall:.4f}; the "
                f"highest recall on this sweep is {reachable:.4f} (at threshold "
                f"{min(rows, key=lambda r: r['threshold'])['threshold']:.2f}). "
                "Lower min_recall or widen `thresholds`."
            )
        key = "precision"

    else:
        raise ValueError(
            f"unknown criterion {criterion!r}; expected 'max_iou' or "
            "'recall_constrained' (there is no 'max_f1' -- it is 'max_iou')."
        )

    pick, _width = _plateau_pick(candidates, key)
    row = dict(candidates[pick])
    return row["threshold"], row


def _print_sweep(rows: list[dict], every: int = 5) -> None:
    """Print the sweep as a table."""
    print(f"{'thr':>6}{'prec':>9}{'recall':>9}{'f1':>8}{'iou':>8}"
          f"{'tp':>8}{'fp':>8}{'fn':>8}")
    for i, r in enumerate(rows):
        if i % every and r is not rows[-1]:
            continue
        print(f"{r['threshold']:>6.2f}{r['precision']:>9.4f}{r['recall']:>9.4f}"
              f"{r['f1']:>8.4f}{r['iou']:>8.4f}{r['tp']:>8d}{r['fp']:>8d}{r['fn']:>8d}")


DEFAULT_CHECKPOINTS = {
    "unet": MODEL_PATH,
    "cnn": os.path.join(MODEL_DIR, "cnn_w16.pt"),
    "rf": os.path.join(MODEL_DIR, "rf_baseline"),
}


def _load_probabilities(
    split: str, checkpoint: str, batch_size: int, device: str, model_kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    One inference pass over ``split``; returns flat (y_true, y_prob).

    Covers every model in the comparison, because a threshold chosen for one of
    them says nothing about the others: the plan's rule is all models or none
    (REVISED_PLAN.md, Step 7). Each branch reuses that model's own evaluation
    path rather than reimplementing it, so the probabilities here are the same
    ones its reported metrics come from.

      - ``unet`` -- dense per-pixel segmentation over the whole patch.
      - ``cnn``  -- the window classifiers; ``checkpoint`` sets W (16 or 32).
      - ``rf``   -- ``checkpoint`` is a joblib *prefix*, not a file.
    """
    if model_kind == "unet":
        from src.data.patch_dataset import MaridaSegmentationDataset
        from src.models.unet import load_checkpoint, resolve_bands

        model, mean, std = load_checkpoint(checkpoint, device=device)
        bands = resolve_bands(checkpoint, model)
        ds = MaridaSegmentationDataset(
            PATCHES_ROOT, os.path.join(SPLITS_DIR, f"{split}_X.txt"),
            bands=bands, mean=mean, std=std,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        return collect_flat_probabilities(model, loader, device)

    if model_kind == "cnn":
        from src.validation.evaluate_cnn import (
            build_loader,
            collect_window_predictions,
        )

        model, _ds, loader, _bands = build_loader(
            checkpoint, batch_size, 0, device, split=split
        )
        return collect_window_predictions(model, loader, device)

    if model_kind == "rf":
        from src.data.dataset_loader import RF_BANDS, load_split
        from src.models.random_forest import load_model, prepare_rf_data

        clf, scaler = load_model(checkpoint)
        bands, labels = load_split(
            PATCHES_ROOT, os.path.join(SPLITS_DIR, f"{split}_X.txt"),
            bands=RF_BANDS,
        )
        # 256*256 == every valid pixel; prepare_rf_data subsamples by default.
        X, y = prepare_rf_data(bands, labels, max_pixels_per_patch=256 * 256)
        return y, clf.predict_proba(scaler.transform(X))[:, 1]

    raise ValueError(f"unknown model_kind {model_kind!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=["val", "test"],
                        help="Split to sweep. Select ONLY on val; --split test is "
                             "for inspection after the threshold is frozen.")
    parser.add_argument("--model", default="unet", choices=["unet", "cnn", "rf"],
                        help="Which model to sweep. A cut chosen for one model "
                             "does not transfer to another, so each needs its own.")
    parser.add_argument("--checkpoint", default=None,
                        help="Defaults per --model (see DEFAULT_CHECKPOINTS). For "
                             "--model cnn this selects the window size; for "
                             "--model rf it is a joblib prefix, not a file.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--criterion", default="max_iou",
                        choices=["max_iou", "recall_constrained"],
                        help="Selection criterion (see select_threshold).")
    parser.add_argument("--min-recall", type=float, default=None,
                        help="Required recall floor for --criterion "
                             "recall_constrained. No default: it is a cost "
                             "judgment and must be argued.")
    parser.add_argument("--apply-to-test", action="store_true",
                        help="After selecting on val, FREEZE the cut and report "
                             "it on test alongside the published 0.5 headline. "
                             "Writes its own JSON; never overwrites "
                             "unet_test_metrics.json.")
    parser.add_argument("--out", default=None,
                        help="Optional path to write the full sweep as JSON.")
    args = parser.parse_args()

    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.model]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | split: {args.split} | model: {args.model} "
          f"| checkpoint: {checkpoint}")

    y_true, y_prob = _load_probabilities(
        args.split, checkpoint, args.batch_size, device, args.model
    )
    print(f"Valid pixels: {len(y_true):,} | debris: {int(y_true.sum()):,}")

    rows = sweep_thresholds(y_true, y_prob)
    _print_sweep(rows)

    payload: dict = {
        "split": args.split, "model": args.model,
        "checkpoint": checkpoint, "sweep": rows,
    }

    if args.split == "test":
        # Inspection only. Printing a "best" row here invites exactly the
        # leakage the module docstring warns about, so report the published
        # operating point instead and refuse to select.
        at_half = sweep_thresholds(y_true, y_prob, thresholds=np.array([0.5]))[0]
        print(f"\nPublished operating point (0.5): P {at_half['precision']:.4f} "
              f"R {at_half['recall']:.4f} F1 {at_half['f1']:.4f} "
              f"IoU {at_half['iou']:.4f}")
        print("No selection made: this is the test split. Selecting here would be "
              "test-set leakage. Run without --split test to choose a cut.")
    else:
        chosen, row = select_threshold(
            y_true, y_prob,
            criterion=args.criterion, min_recall=args.min_recall,
        )
        key = "iou" if args.criterion == "max_iou" else "precision"
        candidates = (rows if args.criterion == "max_iou"
                      else [r for r in rows if r["recall"] >= args.min_recall])
        _, width = _plateau_pick(candidates, key)

        label = args.criterion + (f" (min_recall={args.min_recall})"
                                  if args.min_recall is not None else "")
        print(f"\nSelected on VALIDATION by {label}: threshold {chosen:.2f}")
        print(f"  val P {row['precision']:.4f} R {row['recall']:.4f} "
              f"F1 {row['f1']:.4f} IoU {row['iou']:.4f} "
              f"(TP {row['tp']} FP {row['fp']} FN {row['fn']})")
        print(f"  tied plateau: {width} of {len(candidates)} candidate cuts "
              f"share this {key}; the midpoint was taken.")
        print("  These validation metrics are NOT a generalisation estimate -- "
              "the cut was tuned on them.")

        payload["selection"] = {
            "criterion": args.criterion,
            "min_recall": args.min_recall,
            "threshold": chosen,
            "plateau_width": width,
            "n_candidates": len(candidates),
            "val_row": row,
        }

        if args.apply_to_test:
            print(f"\nFreezing {chosen:.2f} and evaluating on test...")
            yt, yp = _load_probabilities(
                "test", checkpoint, args.batch_size, device, args.model
            )
            frozen = sweep_thresholds(yt, yp, thresholds=np.array([chosen]))[0]
            half = sweep_thresholds(yt, yp, thresholds=np.array([0.5]))[0]
            print(f"  test @ 0.5   (headline): P {half['precision']:.4f} "
                  f"R {half['recall']:.4f} F1 {half['f1']:.4f} "
                  f"IoU {half['iou']:.4f}")
            print(f"  test @ {chosen:.2f} (frozen):   P {frozen['precision']:.4f} "
                  f"R {frozen['recall']:.4f} F1 {frozen['f1']:.4f} "
                  f"IoU {frozen['iou']:.4f}")
            payload["test"] = {"at_half": half, "at_frozen": frozen}

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved to: {args.out}")


if __name__ == "__main__":
    main()
