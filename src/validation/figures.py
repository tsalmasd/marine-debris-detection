"""
Thesis figures for the RF vs. U-Net comparison.

Generates six static figures into ``test/data/outputs/figures/``:

    fig_feature_importance.png  - Random Forest feature importances (which bands
                                  / indices drive the pixel-wise classifier).
    fig_pr_curve.png            - U-Net precision-recall curve on the test split,
                                  with the RF and U-Net operating points marked.
    fig_qualitative.png         - RGB | ground truth | RF | U-Net panels for the
                                  test patches with the most debris.
    fig_training_curve.png      - U-Net training loss and validation F1 per epoch
                                  (two stacked panels; requires unet_history.csv).
    fig_pipeline.png            - schematic of the shared pipeline and the point
                                  at which the three models diverge (thesis 4.1).
    fig_window_cnn.png          - schematic of the window CNN, showing the
                                  centre-pixel label (thesis 7.1).

Colours use the Okabe-Ito colourblind-safe palette. Debris is drawn in the same
vermillion across every panel so identity is never colour-alone-ambiguous.

Run from the repository root (after training/evaluating both models):
    python -m src.validation.figures
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader

from src.data.dataset_loader import RF_BANDS, load_patch
from src.data.patch_dataset import DEBRIS_CLASS, MaridaSegmentationDataset, _read_patch_ids
from src.features.spectral_indices import RF_FEATURE_NAMES
from src.models.random_forest import load_model as load_rf
from src.models.random_forest import predict as rf_predict
from src.models.unet import load_checkpoint as load_unet
from src.models.unet import resolve_bands

PATCHES_ROOT = "data/raw/patches"
SPLITS_DIR = "data/raw/splits"
MODEL_DIR = "test/data/model"
OUTPUT_DIR = "test/data/outputs"
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")

# Okabe-Ito (colourblind-safe)
OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_VERMILLION = "#D55E00"
INK = "#222222"

# Mask display: 0 non-debris (light grey), 1 debris (vermillion), 2 nodata (dark grey)
MASK_CMAP = ListedColormap(["#dddddd", OI_VERMILLION, "#7a7a7a"])


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=INK, length=3)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.grid(axis="both", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- #
# Figure 1: RF feature importance
# --------------------------------------------------------------------------- #
def fig_feature_importance(path: str) -> None:
    clf, _ = load_rf(os.path.join(MODEL_DIR, "rf_baseline"))
    imp = clf.feature_importances_
    order = np.argsort(imp)  # ascending -> largest at top after barh
    names = [RF_FEATURE_NAMES[i] for i in order]
    vals = imp[order]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.barh(names, vals, color=OI_BLUE, height=0.66)
    for y, v in enumerate(vals):
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=8, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Gini importance")
    ax.set_title("Random Forest feature importance", color=INK, fontweight="bold")
    ax.set_xlim(0, vals.max() * 1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


# --------------------------------------------------------------------------- #
# Figure 2: U-Net precision-recall curve
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _collect_probs(model, loader, device):
    model.eval()
    ys, ps = [], []
    for img, target, valid in loader:
        img = img.to(device)
        with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
            logits = model(img)
        prob = torch.sigmoid(logits.squeeze(1).float()).cpu().numpy()
        target = target.numpy().astype(np.uint8)
        valid = valid.numpy() > 0
        for b in range(prob.shape[0]):
            m = valid[b]
            ys.append(target[b][m])
            ps.append(prob[b][m])
    return np.concatenate(ys), np.concatenate(ps)


def _op_point(metrics_json):
    import json
    with open(metrics_json) as f:
        m = json.load(f)["metrics"]
    return m["recall"], m["precision"]


def fig_pr_curve(path: str, device: str) -> None:
    ckpt = os.path.join(MODEL_DIR, "unet_baseline.pt")
    model, mean, std = load_unet(ckpt, device=device)
    ds = MaridaSegmentationDataset(
        PATCHES_ROOT, os.path.join(SPLITS_DIR, "test_X.txt"),
        bands=resolve_bands(ckpt, model), mean=mean, std=std,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    y, p = _collect_probs(model, loader, device)
    prec, rec, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot(rec, prec, color=OI_BLUE, linewidth=2, label=f"U-Net PR curve (AP = {ap:.3f})")

    # operating points from the saved test metrics
    ur, up = _op_point(os.path.join(OUTPUT_DIR, "unet_test_metrics.json"))
    ax.scatter([ur], [up], color=OI_BLUE, s=55, zorder=5, edgecolor="white",
               label=f"U-Net @0.5 (P={up:.2f}, R={ur:.2f})")
    rf_json = os.path.join(OUTPUT_DIR, "rf_baseline_test_metrics.json")
    if os.path.exists(rf_json):
        rr, rp = _op_point(rf_json)
        ax.scatter([rr], [rp], color=OI_ORANGE, marker="D", s=50, zorder=5,
                   edgecolor="white", label=f"Random Forest (P={rp:.2f}, R={rr:.2f})")

    _style(ax)
    ax.set_xlabel("Recall (debris)")
    ax.set_ylabel("Precision (debris)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("U-Net precision-recall (test split)", color=INK, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


# --------------------------------------------------------------------------- #
# Figure 3: qualitative RGB | GT | RF | U-Net panels
# --------------------------------------------------------------------------- #
def _rgb(bands_rf):
    # RF_BANDS = [B02,B03,B04,B06,B08,B11,B12] -> RGB = B04,B03,B02 (idx 2,1,0)
    rgb = np.stack([bands_rf[2], bands_rf[1], bands_rf[0]], axis=-1)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def _mask_img(binary, valid):
    out = binary.astype(np.uint8).copy()  # 0/1
    out[~valid] = 2  # nodata
    return out


def _pick_debris_patches(n):
    ids = _read_patch_ids(os.path.join(SPLITS_DIR, "test_X.txt"))
    scored = []
    for pid in ids:
        try:
            _, label = load_patch(PATCHES_ROOT, pid, bands=["B04"])
        except Exception:
            continue
        c = int((label == DEBRIS_CLASS).sum())
        if c > 0:
            scored.append((c, pid))
    scored.sort(reverse=True)
    return [pid for _, pid in scored[:n]]


def fig_qualitative(path: str, device: str, n: int = 3) -> None:
    clf, scaler = load_rf(os.path.join(MODEL_DIR, "rf_baseline"))
    unet_ckpt = os.path.join(MODEL_DIR, "unet_baseline.pt")
    umodel, mean, std = load_unet(unet_ckpt, device=device)
    unet_bands = resolve_bands(unet_ckpt, umodel)
    mean_a = np.asarray(mean, dtype=np.float32)[:, None, None]
    std_a = np.asarray(std, dtype=np.float32)[:, None, None]

    pids = _pick_debris_patches(n)
    fig, axes = plt.subplots(n, 4, figsize=(10, 2.6 * n))
    if n == 1:
        axes = axes[None, :]
    col_titles = ["RGB", "Ground truth", "Random Forest", "U-Net"]

    for r, pid in enumerate(pids):
        bands_rf, label = load_patch(PATCHES_ROOT, pid, bands=RF_BANDS)
        bands_u, _ = load_patch(PATCHES_ROOT, pid, bands=unet_bands)
        valid = label > 0

        rf_mask = rf_predict(clf, scaler, bands_rf.astype(np.float32))

        norm = np.nan_to_num((bands_u.astype(np.float32) - mean_a) / std_a)
        x = torch.from_numpy(np.ascontiguousarray(norm)).unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
            prob = torch.sigmoid(umodel(x).squeeze().float()).cpu().numpy()
        u_mask = (prob >= 0.5).astype(np.uint8)

        panels = [
            _rgb(bands_rf),
            _mask_img(label == DEBRIS_CLASS, valid),
            _mask_img(rf_mask.astype(bool), valid),
            _mask_img(u_mask.astype(bool), valid),
        ]
        for c, (ax, img) in enumerate(zip(axes[r], panels)):
            if c == 0:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=MASK_CMAP, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10, color=INK, fontweight="bold")
        axes[r][0].set_ylabel(pid.replace("S2_", ""), fontsize=8, color=INK)

    fig.suptitle("Debris in vermillion, nodata in grey", fontsize=9, color=INK, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


# --------------------------------------------------------------------------- #
# Figure 4: U-Net training curves (two stacked panels, never dual-axis)
# --------------------------------------------------------------------------- #
def fig_training_curve(path: str) -> None:
    csv_path = os.path.join("test/data/val", "unet_history.csv")
    if not os.path.exists(csv_path):
        print(f"(skip training curve: {csv_path} not found -- run train_unet first)")
        return
    epochs, loss, f1 = [], [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            loss.append(float(row["train_loss"]))
            f1.append(float(row["val_f1"]))
    best = int(np.argmax(f1))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.6, 5.4), sharex=True)
    ax1.plot(epochs, loss, color=OI_BLUE, linewidth=2)
    ax1.set_ylabel("train loss (BCE+Dice)")
    ax1.set_title("U-Net training curves", color=INK, fontweight="bold")
    _style(ax1)

    ax2.plot(epochs, f1, color=OI_GREEN, linewidth=2)
    ax2.scatter([epochs[best]], [f1[best]], color=OI_VERMILLION, s=50, zorder=5,
                edgecolor="white", label=f"best (epoch {epochs[best]}, F1={f1[best]:.3f})")
    ax2.set_ylabel("val F1 (debris)")
    ax2.set_xlabel("epoch")
    ax2.legend(loc="lower right", fontsize=8, frameon=False)
    _style(ax2)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")



# --------------------------------------------------------------------------- #
# Figure 5: pipeline schematic (thesis Figure 4.1)
# --------------------------------------------------------------------------- #
BOX_FILL = {"data": "#DCEBF5", "model": "#DDF0E8", "eval": "#FBEBD2"}
BOX_EDGE = {"data": OI_BLUE, "model": OI_GREEN, "eval": OI_ORANGE}


def _box(ax, x, y, w, h, title, sub=None, kind="data", title_size=10):
    """Rounded box with a bold title and an optional smaller second line."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=1.6",
            facecolor=BOX_FILL[kind], edgecolor=BOX_EDGE[kind], linewidth=1.4,
        )
    )
    cx = x + w / 2
    if sub is None:
        ax.text(cx, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, color=INK, fontweight="bold")
    else:
        ax.text(cx, y + h * 0.62, title, ha="center", va="center",
                fontsize=title_size, color=INK, fontweight="bold")
        ax.text(cx, y + h * 0.27, sub, ha="center", va="center",
                fontsize=title_size - 2, color="#555555")


def _arrow(ax, x1, y1, x2, y2, colour="#888888"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=1.3,
                                shrinkA=0, shrinkB=0))


def fig_pipeline(path: str) -> None:
    """Thesis Figure 4.1 \u2014 the shared pipeline and where the models diverge."""
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    note = dict(ha="center", fontsize=8.5, color="#777777", style="italic",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    # Row 1: the shared data path
    for i, (title, sub) in enumerate([
            ("Sentinel-2 imagery", "MARIDA, 1,381 patches"),
            ("Preprocessing", "stack, normalise, augment"),
            ("Patch preparation", "256 \u00d7 256, train split only")]):
        _box(ax, 4 + i * 32.5, 82, 27, 13, title, sub, "data")
        if i < 2:
            _arrow(ax, 31.6 + i * 32.5, 88.5, 35.3 + i * 32.5, 88.5)

    # fan out to the three models
    ax.plot([50, 50], [82, 75], color="#888888", linewidth=1.3, zorder=1)
    ax.plot([18, 82], [75, 75], color="#888888", linewidth=1.3, zorder=1)
    for cx in (18, 50, 82):
        _arrow(ax, cx, 75, cx, 68.5)
    ax.text(50, 78.6, "identical data for every model", va="center",
            zorder=3, **note)

    # Row 2: the three models, labelled by receptive field
    for (title, sub), cx in zip(
            [("Random Forest", "1 pixel"),
             ("Window CNN", "16 and 32 pixels"),
             ("U-Net", "256 pixels")], (18, 50, 82)):
        _box(ax, cx - 14, 52, 28, 16, title, sub, "model")

    # converge on the evaluation box
    for cx in (18, 50, 82):
        ax.plot([cx, cx], [52, 41], color="#888888", linewidth=1.3, zorder=1)
    ax.plot([18, 82], [41, 41], color="#888888", linewidth=1.3, zorder=1)
    ax.plot([28.5, 28.5], [41, 36], color="#888888", linewidth=1.3, zorder=1)
    _arrow(ax, 28.5, 36, 28.5, 33.5)
    ax.text(50, 46.5, "receptive field \u2014 the only quantity varied", va="center",
            zorder=3, **note)

    # Row 3: evaluation
    _box(ax, 12, 19, 33, 14, "Evaluation", "same metrics, same pixels", "eval")
    _box(ax, 55, 19, 33, 14, "Model comparison", "context curve, Section 9.3",
         "eval")
    _arrow(ax, 45.4, 26, 54.6, 26)

    for y, line in ((10.5, "Every model is scored on the same 194,863 annotated "
                           "test pixels at the same threshold,"),
                    (5.5, "so that any difference between them is attributable "
                          "to receptive field alone.")):
        ax.text(50, y, line, ha="center", va="center", fontsize=8.5,
                color="#666666")

    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


# --------------------------------------------------------------------------- #
# Figure 6: window CNN schematic (thesis Figure 7.1)
# --------------------------------------------------------------------------- #
def fig_window_cnn(path: str) -> None:
    """Thesis Figure 7.1 \u2014 the centre-pixel formulation and the layer stack."""
    w_in, h_in = 9.0, 5.2
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # --- the window, with its one centre pixel marked ---------------------- #
    # cells are drawn square: the axes are 0-100 on both sides but the figure
    # is not, so the y side must be scaled by the aspect ratio.
    n = 7                                  # odd, so a true centre exists
    sx = 2.3
    sy = sx * w_in / h_in
    x0, y0 = 6.0, 66.0
    mid = n // 2
    for r in range(n):
        for c in range(n):
            centre = (r == mid and c == mid)
            ax.add_patch(Rectangle(
                (x0 + c * sx, y0 + r * sy), sx, sy,
                facecolor=OI_VERMILLION if centre else "#E8EEF2",
                edgecolor="#FFFFFF", linewidth=1.0))
    cx, cy = x0 + n * sx / 2, y0 + n * sy / 2
    ax.text(cx, y0 + n * sy + 1.6, "W \u00d7 W window", ha="center", va="bottom",
            fontsize=9.5, color=INK, fontweight="bold")
    ax.text(cx, 62.5, "7 bands", ha="center", va="center", fontsize=8.5,
            color="#555555")
    ax.text(cx, 58.0, "the shaded centre pixel", ha="center", va="center",
            fontsize=8.5, color=OI_VERMILLION)
    ax.text(cx, 54.2, "carries the label", ha="center", va="center",
            fontsize=8.5, color=OI_VERMILLION)

    _arrow(ax, x0 + n * sx + 1.5, cy, 35.5, cy)

    # --- convolutional trunk ----------------------------------------------- #
    x = 37.0
    for title, sub in [("Conv 3 \u00d7 3, 32", "BN + ReLU + MaxPool"),
                       ("Conv 3 \u00d7 3, 64", "BN + ReLU + MaxPool"),
                       ("Conv 3 \u00d7 3, 128", "BN + ReLU")]:
        _box(ax, x, 72, 17, 16, title, sub, "model", title_size=9)
        x += 17
        if x < 90:
            _arrow(ax, x, 80, x + 4, 80)
            x += 4

    ax.text(62.5, 69.0, "feature map 128 \u00d7 (W/4) \u00d7 (W/4)",
            ha="center", va="top", fontsize=8.5, color="#666666")

    # --- connector down to the dense head ---------------------------------- #
    for seg in (([96, 96], [72, 48]), ([96, 5], [48, 48]), ([5, 5], [48, 29])):
        ax.plot(*seg, color="#888888", linewidth=1.3, zorder=1)
    _arrow(ax, 5, 29, 9.5, 29)

    ax.text(52, 42.0, "flatten, not global pooling: pooling is "
                      "translation-invariant, so a detection in the corner",
            ha="center", va="center", fontsize=8.5, color="#666666",
            style="italic")
    ax.text(52, 37.5, "would count exactly as hard as one at the centre",
            ha="center", va="center", fontsize=8.5, color="#666666",
            style="italic")

    # --- the dense head ----------------------------------------------------- #
    x = 10.0
    for title, sub in [("Flatten", "2,048 / 8,192"), ("Dense 128", "ReLU"),
                       ("Dropout 0.3", None), ("Dense 1", "one logit")]:
        _box(ax, x, 22, 15, 14, title, sub, "eval", title_size=9)
        x += 15
        if title != "Dense 1":
            _arrow(ax, x, 29, x + 4, 29)
            x += 4

    _arrow(ax, 82, 29, 87, 29)
    ax.text(88, 29, "P(debris)", ha="left", va="center", fontsize=9,
            color=INK, fontweight="bold")

    for y, line in ((12, "357,025 parameters at W = 16 and 1,143,457 at W = 32, "
                         "against the U-Net's 17 million."),
                    (6.5, "No softmax: the loss applies its own normalisation, "
                          "so the model returns a raw logit.")):
        ax.text(50, y, line, ha="center", va="center", fontsize=8.5,
                color="#666666")

    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    fig_feature_importance(os.path.join(FIG_DIR, "fig_feature_importance.png"))
    fig_pr_curve(os.path.join(FIG_DIR, "fig_pr_curve.png"), device)
    fig_qualitative(os.path.join(FIG_DIR, "fig_qualitative.png"), device)
    fig_training_curve(os.path.join(FIG_DIR, "fig_training_curve.png"))
    fig_pipeline(os.path.join(FIG_DIR, "fig_pipeline.png"))
    fig_window_cnn(os.path.join(FIG_DIR, "fig_window_cnn.png"))
    print(f"\nFigures written to: {FIG_DIR}")


if __name__ == "__main__":
    main()
