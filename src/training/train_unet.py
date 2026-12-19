"""
Training entrypoint for the U-Net segmentation baseline.

Trains a binary debris / non-debris U-Net on the same MARIDA patches and splits
as the Random Forest baseline, using:

    - 6-band Sentinel-2 input, per-channel normalized on the train split
    - masked BCEWithLogitsLoss (nodata pixels excluded; pos_weight counteracts
      the heavy debris class imbalance)
    - Adam + automatic mixed precision (AMP) on GPU
    - early stopping on validation F1 (debris class)

Outputs (mirroring the RF baseline layout):
    test/data/model/unet_baseline.pt        best checkpoint (weights + norm stats)
    test/data/val/unet_val_metrics.json     validation metrics (+ _report.txt)
    test/data/val/unet_val_report.pdf       one-page PDF report

Run from the repository root:
    python -m src.training.train_unet
    python -m src.training.train_unet --epochs 30 --batch-size 16
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader

from src.data.dataset_loader import DEFAULT_BANDS, MARIDA_BAND_ORDER, RF_BANDS
from src.data.patch_dataset import (
    MaridaSegmentationDataset,
    compute_normalization_stats,
)
from src.models.unet import build_unet, save_checkpoint
from src.validation.evaluate_unet import collect_flat_predictions
from src.validation.metrics import (
    compute_binary_metrics,
    compute_confusion_matrix,
    save_metrics,
)
from src.validation.report import generate_pdf_report

PATCHES_ROOT = "data/raw/patches"
SPLITS_DIR = "data/raw/splits"
MODEL_DIR = "test/data/model"     # trained checkpoint
VAL_OUTPUT_DIR = "test/data/val"  # validation metrics + reports

BAND_SETS = {"default": DEFAULT_BANDS, "rf": RF_BANDS, "all": MARIDA_BAND_ORDER}


def add_recipe_args(parser):
    """
    The flags that define a training recipe, shared with ``sweep_unet``.

    Defined once so the two entrypoints cannot drift: a sweep that trained on
    different bands than its single-run counterpart would be undetectable in the
    output files.
    """
    parser.add_argument("--bands", choices=sorted(BAND_SETS), default="default",
                        help="Input band set. 'default' is the original 6-band "
                             "subset; 'rf' is the 7 bands the Random Forest "
                             "uses, including the red-edge B06 that the FDI "
                             "needs. Defaults to 'default' so an unflagged run "
                             "still reproduces the original result.")
    parser.add_argument("--augment", action="store_true",
                        help="Dihedral augmentation (k*90-degree rotations and "
                             "flips) on the train split only.")
    return parser


LEGACY_TAG = "baseline"       # the original 6-band, un-augmented recipe


def recipe_tag(bands_key: str, augment: bool) -> str:
    """
    Short name for one training recipe: ``baseline``, ``rf7_aug``, ...

    Every artifact a run writes is named from this, so two recipes can never
    overwrite each other's checkpoint, history, metrics or PDF --
    REVISED_PLAN.md's rule that recorded results are never overwritten.
    """
    if bands_key == "default" and not augment:
        return LEGACY_TAG
    return f"{bands_key}{len(BAND_SETS[bands_key])}" + ("_aug" if augment else "")


def ckpt_name(tag: str) -> str:
    """Checkpoint filename for a recipe (the original keeps ``unet_baseline.pt``)."""
    return f"unet_{tag}.pt"


def result_stem(tag: str) -> str:
    """
    Stem for a recipe's result files.

    The original recipe keeps the historical stem ``unet``: ``unet_history.csv``,
    ``unet_val_metrics.json`` and ``unet_test_metrics.json`` are already recorded
    under it and are read by ``figures.py`` and ``ablation_features.py``, so
    renaming them would quietly break those. New recipes get their own stem.
    """
    return "unet" if tag == LEGACY_TAG else f"unet_{tag}"


def stem_for_ckpt(path: str) -> str:
    """:func:`result_stem` for an arbitrary checkpoint path."""
    base = os.path.splitext(os.path.basename(path))[0]
    return "unet" if base == ckpt_name(LEGACY_TAG)[:-3] else base


def masked_bce(criterion, logits, target, valid):
    """Per-pixel BCE averaged over valid (labelled) pixels only."""
    per_px = criterion(logits.squeeze(1), target)  # (N, H, W)
    denom = valid.sum().clamp(min=1.0)
    return (per_px * valid).sum() / denom


def soft_dice_loss(logits, target, valid, eps=1.0):
    """
    Soft Dice loss over valid pixels only, reduced per sample then averaged.

    What this term does on MARIDA is not what its name suggests. The behaviour
    is reported in the thesis rather than fixed -- changing it would change the
    model under comparison -- so it is documented here instead.

    On a patch holding no debris ``tgt.sum()`` is zero, and with ``eps = 1`` the
    term collapses to ``S / (S + 1)``, where ``S`` is the total predicted debris
    probability in that patch. Its derivative is ``1 / (S + 1)**2``: 1.0 at
    ``S = 0``, 0.028 at ``S = 5``, 0.00038 at ``S = 50``. The gradient is
    largest where the patch is already clean and negligible where the model is
    flooding it with false positives, which is backwards for this task.

    Most MARIDA patches hold no debris, so that collapse dominates. On the
    reference batch in ``NEXT_STEPS.md`` -- one patch with debris, seven without
    -- 99.1% of this term comes from the patches with no overlap to optimise,
    and the per-sample mean is 0.7357 against 0.1991 for the same batch pooled.
    ``pos_weight`` does not compensate: it scales ``target == 1`` pixels and an
    empty patch has none, so the distortion is *between* patches, not within
    one, and two identical water pixels get different gradients depending on
    whether their patch happens to contain debris.

    Dice is bounded in [0, 1], but a bounded loss does not bound its gradients.
    ``tests/test_losses.py`` pins every number above.
    """
    prob = torch.sigmoid(logits.squeeze(1)) * valid  # (N, H, W)
    tgt = target * valid
    inter = (prob * tgt).sum(dim=(1, 2))
    denom = prob.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (denom + eps)
    return (1.0 - dice).mean()


def seg_loss(criterion, logits, target, valid):
    """Combined objective: masked BCE (weighted) + soft Dice."""
    return masked_bce(criterion, logits, target, valid) + soft_dice_loss(logits, target, valid)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, max_norm=1.0):
    model.train()
    running = 0.0
    for img, target, valid in loader:
        img = img.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(img)
            loss = seg_loss(criterion, logits, target, valid)

        scaler.scale(loss).backward()
        # Unscale before clipping so max_norm is applied to the true gradients.
        # Gradient clipping is essential here: the large pos_weight (rare debris
        # class) otherwise produces exploding gradients that diverge to NaN.
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)
        scaler.update()
        running += loss.item() * img.size(0)
    return running / len(loader.dataset)


def fit_unet(
    train_loader,
    val_loader,
    mean,
    std,
    pos_weight,
    device,
    *,
    bands,
    epochs,
    lr,
    base_channels,
    patience,
    use_amp,
    ckpt_path,
    seed=42,
    verbose=True,
) -> dict:
    """
    Train one U-Net with early stopping on validation F1, saving the best
    checkpoint to ``ckpt_path``. Returns ``{best_f1, best_epoch, history}``.

    Reusable across seeds (the multi-seed sweep calls this directly with prebuilt
    loaders, so the cached datasets are built only once).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_unet(
        in_channels=len(bands), n_classes=1, base_channels=base_channels
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(
        reduction="none",
        pos_weight=torch.tensor([pos_weight], device=device),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_f1, best_epoch, no_improve = -1.0, -1, 0
    history = []
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, use_amp)
        y_val, y_pred = collect_flat_predictions(model, val_loader, device)
        val_f1 = f1_score(y_val, y_pred, zero_division=0)
        history.append((epoch, loss, float(val_f1)))
        if verbose:
            print(f"Epoch {epoch:3d}/{epochs} | loss {loss:.4f} | val F1 {val_f1:.4f}", end="")

        if val_f1 > best_f1:
            best_f1, best_epoch, no_improve = val_f1, epoch, 0
            save_checkpoint(
                model, ckpt_path, mean, std, bands=bands,
                extra={"best_epoch": epoch, "val_f1": float(val_f1), "seed": seed},
            )
            if verbose:
                print("  <- best (saved)")
        else:
            no_improve += 1
            if verbose:
                print(f"  (no improve {no_improve}/{patience})")
            if no_improve >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best F1 {best_f1:.4f} @ epoch {best_epoch}).")
                break

    return {"best_f1": best_f1, "best_epoch": best_epoch, "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--max-pos-weight", type=float, default=20.0,
                        help="Cap on the BCE pos_weight. The raw imbalance ratio (~220) "
                             "destabilizes training; Dice loss handles the rest of the imbalance.")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early-stop after this many epochs without val-F1 improvement.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true",
                        help="Enable mixed-precision training. Off by default: with the large "
                             "pos_weight the GradScaler path is numerically unstable (NaN loss), "
                             "and fp32 fits comfortably for this dataset size.")
    add_recipe_args(parser)
    args = parser.parse_args()
    bands = BAND_SETS[args.bands]
    tag = recipe_tag(args.bands, args.augment)
    stem = result_stem(tag)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = args.amp and device == "cuda"
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} | AMP: {use_amp}")
    print(f"Recipe '{tag}': bands ({len(bands)}) {bands} | augment: {args.augment}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(VAL_OUTPUT_DIR, exist_ok=True)

    train_split = os.path.join(SPLITS_DIR, "train_X.txt")
    val_split = os.path.join(SPLITS_DIR, "val_X.txt")

    print("Computing normalization stats on train split...")
    mean, std = compute_normalization_stats(PATCHES_ROOT, train_split, bands=bands)
    print(f"  per-channel mean: {np.round(mean, 2)}")
    print(f"  per-channel std : {np.round(std, 2)}")

    print("Loading datasets (cached in RAM)...")
    train_ds = MaridaSegmentationDataset(
        PATCHES_ROOT, train_split, bands=bands, mean=mean, std=std,
        augment=args.augment, seed=args.seed,
    )
    val_ds = MaridaSegmentationDataset(
        PATCHES_ROOT, val_split, bands=bands, mean=mean, std=std,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    raw_pos_weight = train_ds.compute_pos_weight()
    pos_weight = min(raw_pos_weight, args.max_pos_weight)
    print(f"Train patches: {len(train_ds)} | Val patches: {len(val_ds)} | "
          f"pos_weight: {pos_weight:.1f} (raw {raw_pos_weight:.1f}, capped at {args.max_pos_weight:.0f})")

    n_params = sum(p.numel() for p in build_unet(
        in_channels=len(bands), base_channels=args.base_channels).parameters())
    print(f"U-Net parameters: {n_params:,}")

    ckpt_path = os.path.join(MODEL_DIR, ckpt_name(tag))
    result = fit_unet(
        train_loader, val_loader, mean, std, pos_weight, device,
        bands=bands, epochs=args.epochs, lr=args.lr,
        base_channels=args.base_channels,
        patience=args.patience, use_amp=use_amp, ckpt_path=ckpt_path, seed=args.seed,
    )
    best_epoch, history = result["best_epoch"], result["history"]
    print(f"\nBest val F1 {result['best_f1']:.4f} at epoch {best_epoch}. Checkpoint: {ckpt_path}")

    # Persist the training history so the loss / val-F1 curve is reproducible.
    history_path = os.path.join(VAL_OUTPUT_DIR, f"{stem}_history.csv")
    with open(history_path, "w") as f:
        f.write("epoch,train_loss,val_f1\n")
        for e, l, v in history:
            f.write(f"{e},{l:.6f},{v:.6f}\n")
    print(f"Training history saved to: {history_path}")

    # Final validation report from the best checkpoint.
    from src.models.unet import load_checkpoint
    model, mean, std = load_checkpoint(ckpt_path, device=device)
    y_val, y_pred = collect_flat_predictions(model, val_loader, device)

    report = classification_report(
        y_val, y_pred, target_names=["Non-Debris", "Debris"], digits=4,
        labels=[0, 1], zero_division=0,
    )
    print(report)
    metrics = compute_binary_metrics(y_val, y_pred)

    metrics_prefix = os.path.join(VAL_OUTPUT_DIR, f"{stem}_val")
    save_metrics(
        metrics_prefix, metrics, report_text=report,
        extra={
            "model": stem,
            "bands": list(bands),
            "augment": bool(args.augment),
            "split": "val",
            "best_epoch": best_epoch,
            "n_samples": int(len(y_val)),
            "n_debris": int(y_val.sum()),
            "n_non_debris": int((y_val == 0).sum()),
        },
    )
    print(f"Validation metrics saved to: {metrics_prefix}_metrics.json")

    pdf_path = f"{metrics_prefix}_report.pdf"
    generate_pdf_report(
        pdf_path,
        title=f"U-Net ({len(bands)}-band) — Validation Set (selection scores)",
        metrics=metrics,
        confusion=compute_confusion_matrix(y_val, y_pred),
        report_text=report,
        meta={
            "model": (f"U-Net ({len(bands)}-band"
                      f"{', augmented' if args.augment else ''}, "
                      f"base_channels={args.base_channels})"),
            "split": "validation",
            "best epoch": best_epoch,
            "samples": f"{len(y_val):,} pixels (all valid, no subsampling)",
            "debris pixels": f"{int(y_val.sum()):,}",
            "non-debris pixels": f"{int((y_val == 0).sum()):,}",
        },
    )
    print(f"Validation PDF report saved to: {pdf_path}")


if __name__ == "__main__":
    main()
