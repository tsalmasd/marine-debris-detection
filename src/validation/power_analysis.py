"""
How small a difference could this benchmark have detected?

``bootstrap.py`` answers "do these models differ on MARIDA's test split?" and the
answer is almost always no: of the twenty-four paired differences it reports,
twenty-one have a 95% interval containing zero. A negative result of that shape
invites one obvious objection -- that no difference was found because none
*could* have been found -- and an unquantified caveat is no answer to it. This
module quantifies it.

The quantity is the **minimum detectable effect** (MDE): the smallest true
difference in a metric that this evaluation protocol would be expected to
resolve. It follows from the standard error of the paired contrast, which the
bootstrap already estimates:

    MDE(power) = (z_{1-alpha/2} + z_{power}) * SE_paired

Two readings are reported, because they answer different questions:

* ``mde_ci`` = 1.96 * SE -- the smallest effect whose 95% interval would exclude
  zero *half* the time. This is the threshold implied by the way results are
  actually read off ``bootstrap.py``, and it is the optimistic figure.
* ``mde_80`` = 2.802 * SE -- the conventional MDE, the effect that would be
  detected in 80% of repetitions. This is the figure to quote.

Both are then set against the **observed spread**: the range of point estimates
across the models actually trained. When the spread is several times smaller
than the MDE, the experiment was never capable of ordering these models, and
saying so precisely is a stronger claim than apologising for the test split's
size.

What makes the extrapolation honest. The claim "this would need N times more
test data" rests on SE shrinking as 1/sqrt(n). Rather than assume that, this
module measures it: it re-runs the paired bootstrap drawing 0.25x, 0.5x, 1x, 2x
and 4x the available patches and fits the observed exponent. Draws larger than
the split simulate a bigger benchmark *drawn from the same patch distribution*,
which is the bootstrap's own assumption and is stated as such in the output.
A benchmark that is larger because it annotates harder scenes is not described
by this curve.

The design effect is reported for the same reason. Treating MARIDA's 381 debris
pixels as independent draws -- a binomial standard error -- would give a far
narrower interval than the patch-level bootstrap does, because debris occurs in
contiguous slicks and a model that finds one slick gets all of its pixels at
once. The ratio of the two variances is the design effect, and dividing the
pixel count by it gives the **effective sample size**: the number of independent
pixels this split is actually worth. That single number is the cleanest
statement of the benchmark's limit.

Run from the repository root (needs the same trained models as the bootstrap):
    python -m src.validation.power_analysis
    python -m src.validation.power_analysis --target-f1-delta 0.02
    python -m src.validation.power_analysis --compare-n-patches 728   # MADOS
    python -m src.validation.power_analysis --unet-ckpt test/data/model/unet_rf7_aug.pt

The per-patch confusion counts are cached, so repeat runs with different
hypotheses cost nothing and need neither a GPU nor the checkpoints:
    python -m src.validation.power_analysis --counts test/data/outputs/patch_counts.npz
"""

import argparse
import json
import os

import numpy as np

from src.validation.bootstrap import (METRIC_KEYS, MODEL_LABELS, MODEL_ORDER,
                                      OUTPUT_DIR, UNET_PATH, DEFAULT_CNN_CKPTS,
                                      collect_patch_counts, metrics_from_counts)

# z_{0.975} for a two-sided 95% test, and z_{0.80} for 80% power. Hard-coded
# rather than pulled from scipy: they are constants of the reporting convention,
# not parameters, and the module should not acquire a scipy dependency for two
# numbers that can be checked against any table.
Z_ALPHA = 1.959964
Z_POWER_80 = 0.841621

SCALE_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)


def resample_metrics(counts: dict, n_draw: int, n_boot: int, seed: int,
                     block: int = 256) -> dict:
    """
    Paired bootstrap metric distributions when ``n_draw`` patches are drawn.

    Every model sees the same resampled patch indices, exactly as in
    :func:`bootstrap.bootstrap`, so differences taken between the returned
    distributions are paired contrasts. ``n_draw`` is deliberately free of the
    number of patches available: drawing more simulates a larger benchmark from
    the same patch distribution, which is what the scaling curve needs.

    Resamples are generated in blocks because the intermediate index array is
    ``(n_boot, n_draw)``; at 4x the split and 2,000 resamples, doing it in one
    allocation would cost hundreds of MB for no benefit.
    """
    names = list(counts)
    n_patches = len(counts[names[0]])
    rng = np.random.default_rng(seed)
    out = {n: {k: np.empty(n_boot) for k in METRIC_KEYS} for n in names}

    done = 0
    while done < n_boot:
        b = min(block, n_boot - done)
        idx = rng.integers(0, n_patches, size=(b, n_draw))
        for name in names:
            totals = counts[name][idx].sum(axis=1)
            m = metrics_from_counts(totals[:, 0], totals[:, 1], totals[:, 2])
            for k in METRIC_KEYS:
                out[name][k][done:done + b] = m[k]
        done += b
    return out


def paired_standard_errors(dists: dict, ordered: list[str]) -> dict:
    """
    Standard error of every ordered pairwise contrast, per metric.

    The SE of a *paired* difference is the SD of the per-resample difference,
    not the combination of the two marginal SEs: an easy draw of patches is easy
    for both models, and that shared component cancels. Ignoring the pairing
    would overstate the SE and so overstate the MDE, which would make the
    benchmark look even weaker than it is.
    """
    out = {}
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            out[f"{b}_minus_{a}"] = {
                k: float(np.std(dists[b][k] - dists[a][k], ddof=1))
                for k in METRIC_KEYS
            }
    return out


def mde_table(ses: dict) -> dict:
    """Minimum detectable effect per contrast and metric, at both readings."""
    return {
        contrast: {
            k: {
                "se": se,
                "mde_ci": Z_ALPHA * se,
                "mde_80": (Z_ALPHA + Z_POWER_80) * se,
            }
            for k, se in per_metric.items()
        }
        for contrast, per_metric in ses.items()
    }


def observed_spread(point: dict, ordered: list[str]) -> dict:
    """
    Range of the point estimates across models, per metric.

    This is the effect size the experiment would have to resolve to order the
    models at all. It is the honest comparator for the MDE: if no pair of models
    differs by more than a fraction of the MDE, the ranking in the results table
    is noise regardless of how the intervals are read.
    """
    out = {}
    for k in METRIC_KEYS:
        vals = {m: point[m][k] for m in ordered}
        lo_m = min(vals, key=vals.get)
        hi_m = max(vals, key=vals.get)
        out[k] = {"min": vals[lo_m], "min_model": lo_m,
                  "max": vals[hi_m], "max_model": hi_m,
                  "spread": vals[hi_m] - vals[lo_m]}
    return out


def scaling_curve(counts: dict, ordered: list[str], n_boot: int, seed: int,
                  factors=SCALE_FACTORS) -> dict:
    """
    Measured dependence of the paired SE on the number of test patches.

    Returns the mean SE over all contrasts at each scale factor, per metric,
    plus the exponent of a least-squares fit of log(SE) against log(n). The
    theoretical value is -0.5; reporting the measured one is what turns "you
    would need N times more data" from an assumption into a finding.
    """
    n_patches = len(counts[ordered[0]])
    rows = []
    for f in factors:
        n_draw = max(1, int(round(f * n_patches)))
        dists = resample_metrics(counts, n_draw, n_boot, seed)
        ses = paired_standard_errors(dists, ordered)
        rows.append({
            "factor": f,
            "n_patches": n_draw,
            "mean_se": {k: float(np.mean([s[k] for s in ses.values()]))
                        for k in METRIC_KEYS},
        })

    logs_n = np.log([r["n_patches"] for r in rows])
    exponents = {}
    for k in METRIC_KEYS:
        logs_se = np.log([r["mean_se"][k] for r in rows])
        exponents[k] = float(np.polyfit(logs_n, logs_se, 1)[0])
    return {"points": rows, "fitted_exponent": exponents,
            "theoretical_exponent": -0.5,
            "note": "Factors above 1.0 simulate a larger benchmark drawn from "
                    "this split's patch distribution. A larger benchmark that "
                    "annotates systematically harder scenes is not described by "
                    "this curve."}


def required_scaling(mdes: dict, spread: dict, target_delta: dict | None = None) -> dict:
    """
    How many times more test patches an effect of a given size would need.

    Under SE proportional to 1/sqrt(n) -- the exponent measured by
    :func:`scaling_curve` -- the MDE scales the same way, so reaching a target
    effect requires ``(mde_80 / target)**2`` times the patches. The default
    target is the observed spread between the best and worst model on that
    metric: the effect the experiment would need to resolve for its ranking to
    mean anything.
    """
    out = {}
    for k in METRIC_KEYS:
        target = (target_delta or {}).get(k) or spread[k]["spread"]
        vals = [m[k]["mde_80"] for m in mdes.values()]
        worst, best, mean = max(vals), min(vals), float(np.mean(vals))
        # The mean over contrasts is the figure to quote: the best contrast is
        # the luckiest pair of models, and a claim about the experiment as a
        # whole should not rest on it.
        out[k] = {
            "target_delta": target,
            "mde_80_best_contrast": best,
            "mde_80_mean_contrast": mean,
            "mde_80_worst_contrast": worst,
            "patches_multiplier_best": (best / target) ** 2 if target > 0 else None,
            "patches_multiplier_mean": (mean / target) ** 2 if target > 0 else None,
            "patches_multiplier_worst": (worst / target) ** 2 if target > 0 else None,
        }
    return out


def design_effect(counts: dict, dists: dict, point: dict, ordered: list[str],
                  n_debris: int) -> dict:
    """
    Variance inflation from clustering, and the resulting effective sample size.

    The naive comparator for recall is a binomial standard error over the
    annotated debris pixels, ``sqrt(r(1-r)/n_debris)``, which is what one would
    write down if those pixels were independent draws. They are not: debris
    occurs in contiguous slicks. The ratio of the patch-bootstrap variance to
    that binomial variance is the design effect, and ``n_debris`` divided by it
    is the number of independent pixels the split is worth.

    Precision is treated the same way, over each model's predicted-positive
    count rather than the annotated count, since that is its denominator.
    """
    out = {}
    for m in ordered:
        tp, fp, fn = counts[m].sum(axis=0)
        n_pred_pos = int(tp + fp)
        entry = {}
        for k, n_eff_base, p in (("recall", n_debris, point[m]["recall"]),
                                 ("precision", n_pred_pos, point[m]["precision"])):
            se_boot = float(np.std(dists[m][k], ddof=1))
            se_binom = float(np.sqrt(p * (1 - p) / n_eff_base)) if n_eff_base else 0.0
            deff = (se_boot / se_binom) ** 2 if se_binom > 0 else None
            entry[k] = {
                "denominator_pixels": n_eff_base,
                "se_patch_bootstrap": se_boot,
                "se_binomial_if_independent": se_binom,
                "design_effect": deff,
                "effective_sample_size": (n_eff_base / deff) if deff else None,
            }
        out[m] = entry
    return out


def _print_report(res: dict, ordered: list[str]) -> None:
    n_p, n_d = res["n_patches"], res["n_debris_pixels"]
    print(f"\n=== detectability on {n_p} test patches / {n_d} debris pixels "
          f"({res['n_boot']:,} resamples) ===\n")

    head = (f"{'metric':>10} | {'spread':>7} | {'MDE(80%) best/mean/worst':>26} | "
            f"{'mean/spread':>11}")
    print(head)
    print("-" * len(head))
    for k in METRIC_KEYS:
        sp = res["observed_spread"][k]["spread"]
        r = res["required_scaling"][k]
        trio = (f"{r['mde_80_best_contrast']:.3f} / "
                f"{r['mde_80_mean_contrast']:.3f} / "
                f"{r['mde_80_worst_contrast']:.3f}")
        ratio = r["mde_80_mean_contrast"] / sp if sp > 0 else float("nan")
        print(f"{k:>10} | {sp:>7.3f} | {trio:>26} | {ratio:>10.1f}x")
    print("\n'mean/spread' is the MDE averaged over contrasts divided by the "
          "observed spread:\nhow many times larger a difference would have to "
          "be before this split could\nresolve it. Above 1 means the ranking in "
          "the results table is not resolvable.\n")

    print("=== test patches required to resolve the target difference ===\n")
    head = (f"{'metric':>10} | {'target':>7} | {'x patches (mean)':>17} | "
            f"{'implies':>14} | {'range':>14}")
    print(head)
    print("-" * len(head))
    for k in METRIC_KEYS:
        r = res["required_scaling"][k]
        mult = r["patches_multiplier_mean"]
        if mult is None:
            continue
        print(f"{k:>10} | {r['target_delta']:>7.3f} | {mult:>16.1f}x | "
              f"{int(round(mult * n_p)):>9,} patches | "
              f"{r['patches_multiplier_best']:>5.1f}-{r['patches_multiplier_worst']:.1f}x")

    print("\n=== measured SE scaling ===\n")
    for k in METRIC_KEYS:
        e = res["scaling_curve"]["fitted_exponent"][k]
        print(f"  {k:>10}: SE ~ n^{e:+.3f}   (theory: -0.500)")
    print("\n  n_patches | " + " | ".join(f"{k:>9}" for k in METRIC_KEYS))
    for row in res["scaling_curve"]["points"]:
        print(f"  {row['n_patches']:>9} | " +
              " | ".join(f"{row['mean_se'][k]:>9.4f}" for k in METRIC_KEYS))

    print("\n=== clustering: what the annotated pixels are actually worth ===\n")
    head = (f"{'model':>20} | {'metric':>9} | {'px':>7} | {'SE boot':>8} | "
            f"{'SE binom':>8} | {'deff':>5} | {'eff. n':>7}")
    print(head)
    print("-" * len(head))
    for m in ordered:
        label = MODEL_LABELS.get(m, m)
        for k in ("recall", "precision"):
            d = res["design_effect"][m][k]
            print(f"{label:>20} | {k:>9} | {d['denominator_pixels']:>7,} | "
                  f"{d['se_patch_bootstrap']:>8.4f} | "
                  f"{d['se_binomial_if_independent']:>8.4f} | "
                  f"{d['design_effect']:>5.1f} | "
                  f"{d['effective_sample_size']:>7.0f}")
            label = ""

    if res.get("comparison"):
        c = res["comparison"]
        print(f"\n=== a benchmark of {c['n_patches']} patches "
              f"({c['factor']:.2f}x this one) ===\n")
        for k in METRIC_KEYS:
            print(f"  {k:>10}: MDE(80%) {res['required_scaling'][k]['mde_80_mean_contrast']:.3f}"
                  f" -> {c['mde_80_mean'][k]:.3f}   "
                  f"(target {res['required_scaling'][k]['target_delta']:.3f})")
        print(f"\n  {c['note']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cnn-ckpt", nargs="*", default=DEFAULT_CNN_CKPTS)
    parser.add_argument("--unet-ckpt", default=UNET_PATH)
    parser.add_argument("--counts", default=os.path.join(OUTPUT_DIR, "patch_counts.npz"),
                        help="cache of per-patch TP/FP/FN counts. Loaded if it "
                             "exists, written if it does not, so the analysis "
                             "can be re-run with new hypotheses without a GPU.")
    parser.add_argument("--recount", action="store_true",
                        help="ignore the cache and re-score every model.")
    parser.add_argument("--target-f1-delta", type=float, default=None,
                        help="resolve this F1 difference instead of the observed "
                             "spread when computing the required test-set size.")
    parser.add_argument("--compare-n-patches", type=int, default=None,
                        help="report the MDE a benchmark of this many test "
                             "patches would reach, assuming the same patch "
                             "distribution. 728 is the MADOS test split.")
    parser.add_argument("--out", default=os.path.join(OUTPUT_DIR, "power_analysis.json"))
    args = parser.parse_args()

    cnn_ckpts = [c for c in args.cnn_ckpt if c]
    if os.path.exists(args.counts) and not args.recount:
        blob = np.load(args.counts, allow_pickle=False)
        counts = {k: blob[k] for k in blob.files if k != "_n_debris"}
        n_debris = int(blob["_n_debris"][0])
        n_patches = len(next(iter(counts.values())))
        print(f"Loaded cached counts for {list(counts)} "
              f"({n_patches} patches, {n_debris} debris pixels) from {args.counts}")
    else:
        counts, patch_ids, n_debris = collect_patch_counts(
            threshold=args.threshold, cnn_ckpts=cnn_ckpts,
            unet_ckpt=args.unet_ckpt)
        os.makedirs(os.path.dirname(args.counts) or ".", exist_ok=True)
        np.savez(args.counts, _n_debris=np.array([n_debris]), **counts)
        print(f"Cached per-patch counts to {args.counts}")

    ordered = [m for m in MODEL_ORDER if m in counts]
    n_patches = len(counts[ordered[0]])

    point = {m: {k: float(v) for k, v in
                 metrics_from_counts(*counts[m].sum(axis=0)).items()}
             for m in ordered}
    dists = resample_metrics(counts, n_patches, args.n_boot, args.seed)
    ses = paired_standard_errors(dists, ordered)
    mdes = mde_table(ses)
    spread = observed_spread(point, ordered)
    target = {"f1": args.target_f1_delta} if args.target_f1_delta else None

    res = {
        "point_estimate": point,
        "paired_standard_errors": ses,
        "mde": mdes,
        "observed_spread": spread,
        "required_scaling": required_scaling(mdes, spread, target),
        "scaling_curve": scaling_curve(counts, ordered, args.n_boot, args.seed),
        "design_effect": design_effect(counts, dists, point, ordered, n_debris),
        "n_patches": n_patches,
        "n_debris_pixels": n_debris,
        "n_boot": args.n_boot,
        "bootstrap_seed": args.seed,
        "threshold": args.threshold,
        "models": ordered,
        "unet_checkpoint": args.unet_ckpt,
        "cnn_checkpoints": cnn_ckpts,
        "z_alpha_two_sided_95": Z_ALPHA,
        "z_power_80": Z_POWER_80,
        "note": "MDE is for the promoted checkpoints on this test split. It "
                "bounds what the evaluation can resolve; it says nothing about "
                "seed-to-seed training variance, which sweep_*.py reports and "
                "which is larger for the U-Net.",
    }

    if args.compare_n_patches:
        f = args.compare_n_patches / n_patches
        exps = res["scaling_curve"]["fitted_exponent"]
        res["comparison"] = {
            "n_patches": args.compare_n_patches,
            "factor": f,
            "mde_80_mean": {k: res["required_scaling"][k]["mde_80_mean_contrast"]
                            * f ** exps[k] for k in METRIC_KEYS},
            "note": "Extrapolated with the measured exponent, assuming the "
                    "larger split has the same per-patch difficulty and the "
                    "same debris prevalence. A different sensor or annotation "
                    "protocol breaks that assumption.",
        }

    _print_report(res, ordered)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nPower analysis saved to: {args.out}")


if __name__ == "__main__":
    main()
