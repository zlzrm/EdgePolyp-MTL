"""Verify all 25 runs, report sample SD across folds, and test paired M4 - M0 differences."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from run_5fold_ablation import (
    CKPT, CONFIG, OUT, ROOT, cohorts, config, digest, read, verify_evaluation, verify_training,
)
from src.engine.metrics import summarize_classification
from src.engine.trainer import write_json

MODELS = list(CONFIG["experiments"])
SEG = ("mdice", "miou", "hd95", "mae", "small_polyp_mdice")
CLS = ("auc", "balanced_acc", "macro_f1", "sensitivity", "specificity", "acc")
B = 2000
SEED = 42


def column(rows, field):
    return np.asarray([r[field] for r in rows])


def signed_rank(d):
    """Exact conditional two-sided null distribution with tied midranks and zero pairs removed."""
    d = d[d != 0]
    # Double all ranks to make even half-integer ranks integral. Each nonzero
    # difference independently contributes either its rank or 0 with probability 1/2.
    ranks = (2 * rankdata(np.abs(d), method="average")).astype(int)
    cutoff = min(int(ranks[d > 0].sum()), int(ranks[d < 0].sum()))
    if len(d) == 0:
        return {"W": 0.0, "nonzero": 0, "p": 1.0}
    # At n <= 1000 all 2**n sign configurations fit in the float64 exponent range.
    # Only the smaller tail is needed. Use overlapping slices with an independent RHS.
    counts = np.zeros(cutoff + 1, dtype=np.float64)
    counts[0] = 1.0
    high = 0
    for rank in np.sort(ranks):
        high = min(cutoff, high + int(rank))
        if rank <= high:
            counts[rank:high + 1] += counts[:high + 1 - rank].copy()
    p = min(1.0, float(np.ldexp(counts.sum(), 1 - len(d))))
    return {"W": cutoff / 2, "nonzero": len(d), "p": p}


def interval(x):
    return np.quantile(x, (0.025, 0.975)).tolist()


def paired_seg(d):
    rng = np.random.default_rng(SEED)
    samples = d[rng.integers(0, len(d), size=(B, len(d)))]
    return {"n": len(d), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "mean_ci95": interval(samples.mean(axis=1)), "median_ci95": interval(np.median(samples, axis=1)),
            "wilcoxon": signed_rank(d)}


def paired_auc(y, p0, p4):
    """Stratified paired bootstrap. Approximate H0 by centering draws at the observed difference."""
    rng = np.random.default_rng(SEED)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    auc0, auc4 = float(roc_auc_score(y, p0)), float(roc_auc_score(y, p4))
    observed = auc4 - auc0
    draws = np.empty(B)
    for i in range(B):
        idx = np.concatenate((rng.choice(pos, len(pos)), rng.choice(neg, len(neg))))
        labels = y[idx]
        draws[i] = roc_auc_score(labels, p4[idx]) - roc_auc_score(labels, p0[idx])
    extreme = np.count_nonzero(np.abs(draws - observed) >= abs(observed))
    return {"n": len(y), "n_positive": int(y.sum()), "auc_m0": auc0, "auc_m4": auc4,
            "diff": observed, "ci95": interval(draws), "p": (1 + int(extreme)) / (B + 1)}


def fold_metrics(ev):
    row = {}
    for prefix, group in (("bkai", ev["bkai_val_seg"]), ("kvasir", ev["kvasir"])):
        row.update({f"{prefix}_{k}": group[k] for k in SEG})
    for prefix, subset in (("bkai_cls", "all"), ("bkai_pure", "pure")):
        row.update({f"{prefix}_{k}": ev["bkai_val_cls"][subset][k] for k in CLS})
    return row


def save_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def collect():
    folds, external = cohorts()
    values, oof, ext_dice = {}, {}, {}
    reference = {}
    for model in MODELS:
        metrics, held_out, external_scores = [], [], []
        for fold in range(5):
            sub = Path(model) / f"fold_{fold}"
            folder = OUT / sub
            checkpoint = CKPT / sub / "best.pt"
            if list(checkpoint.parent.iterdir()) != [checkpoint]:
                raise ValueError(f"Expected only best.pt in {sub}")
            best = verify_training(folder, checkpoint, config(model, fold), model, folds)
            ev, a, b = verify_evaluation(folder, model, best, folds[fold], external)
            for key, rows in ((fold, a), ("external", b)):
                ids = [(r["image_id"], r["area_ratio"]) for r in rows]
                if reference.setdefault(key, ids) != ids:
                    raise ValueError("Inconsistent image or mask across models")
            metrics.append(fold_metrics(ev))
            held_out.extend({**r, "fold": fold} for r in a)
            external_scores.append(column(b, "dice"))
        ordered = sorted(held_out, key=lambda r: r["image_id"])
        if len(ordered) != 1000 or len({r["image_id"] for r in ordered}) != 1000:
            raise ValueError(f"{model} has incomplete or duplicate OOF coverage")
        oof[model] = ordered
        ext_dice[model] = np.mean(external_scores, axis=0)
        values[model] = {k: [m[k] for m in metrics] for k in metrics[0]}
    return values, oof, ext_dice


def paired_subset(ref, other, *, segmentation=True, classification=True):
    """Both arms are ordered by image ID. Positive differences favor M1 for overlap/AUC."""
    if [r["image_id"] for r in ref] != [r["image_id"] for r in other]:
        raise ValueError("Image pairing failed")
    result = {}
    if segmentation:
        if not np.array_equal(column(ref, "area_ratio"), column(other, "area_ratio")):
            raise ValueError("Mask mismatch")
        for key in ("dice", "iou", "hd95"):
            diff = column(ref, key) - column(other, key)
            result[key] = paired_seg(diff)
            if key == "dice":
                result["small_dice"] = paired_seg(diff[column(ref, "area_ratio") < 0.05])
    if classification:
        for key in ("y_true", "is_mixed"):
            if not np.array_equal(column(ref, key), column(other, key)):
                raise ValueError("Label mismatch")
        y, a, b = column(ref, "y_true"), column(other, "y_prob"), column(ref, "y_prob")
        for key, mask in (("auc_all", np.ones(len(y), bool)), ("auc_pure", column(ref, "is_mixed") == 0)):
            stats = paired_auc(y[mask], a[mask], b[mask])
            stats["auc_comparator"] = stats.pop("auc_m0")
            stats["auc_m1"] = stats.pop("auc_m4")
            result[key] = stats
    return result


def average_external(sets):
    """Average each metric over folds within image before any paired test."""
    if len(sets) != 5 or any(len(s) != 1000 for s in sets):
        raise ValueError("Require five full Kvasir runs")
    result = []
    for group in zip(*sets):
        if len({(r["image_id"], r["area_ratio"]) for r in group}) != 1:
            raise ValueError("Kvasir pairing mismatch")
        row = group[0].copy()
        for key in ("dice", "iou", "hd95"):
            row[key] = float(np.mean([r[key] for r in group]))
        result.append(row)
    return result


def m1_final():
    from run_5fold_ablation import predictions
    import scipy
    import sklearn

    _, oof, _ = collect()
    _, external = cohorts()
    ext = {m: average_external([predictions(OUT / m / f"fold_{i}/kvasir.csv", external, False)
                                for i in range(5)]) for m in (MODELS[0], MODELS[1], MODELS[4])}
    previous = read(OUT / "stats_tests.json")
    report = {k: previous[k] for k in ("unit", "seg_test", "ci", "auc_test", "multiplicity")}
    report.update(direction="M1 minus comparator", B=B, seed=SEED, kvasir_unit="per-image fold means",
                  small="ground truth area fraction < 0.05", software=dict(numpy=np.__version__,
                  scipy=scipy.__version__, sklearn=sklearn.__version__))
    for model in (MODELS[0], MODELS[4]):
        report[model] = dict(bkai=paired_subset(oof[MODELS[1]], oof[model]),
                             kvasir=paired_subset(ext[MODELS[1]], ext[model], classification=False))
        print(model, report[model]["bkai"]["dice"], report[model]["kvasir"]["dice"], flush=True)
    write_json(OUT / "stats_tests_m1_final.json", report)


def main():
    for path, sha in read(OUT / "archive_sha256.json").items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"Fold 0 archive changed: {path}")
    values, oof, ext = collect()
    m0, m4 = MODELS[0], MODELS[-1]
    a, b = oof[m0], oof[m4]
    for key in ("image_id", "fold", "y_true", "is_mixed"):
        if not np.array_equal(column(a, key), column(b, key)):
            raise ValueError(f"Unpaired OOF {key}")
    y = column(a, "y_true")
    pure = column(a, "is_mixed") == 0
    p0, p4 = column(a, "y_prob"), column(b, "y_prob")
    stats = {
        "direction": "M4 - M0", "oof_n": len(a), "pure_n": int(pure.sum()), "B": B, "seed": SEED,
        "unit": "Image. Same held-out fold used for checkpoint selection and evaluation.",
        "seg_test": "Two-sided exact conditional Wilcoxon. Drop zeros, midrank ties, DP over signs.",
        "ci": "Paired image bootstrap percentile 95% CI. AUC stratified by true class.",
        "auc_test": "Two-sided centered bootstrap p=(1+count(abs(draw-estimate)>=abs(estimate)))/(B+1)",
        "kvasir_unit": "Pair per-image mean Dice across five fold models, 1000 images.",
        "multiplicity": "Unadjusted exploratory p-values. Overlapping training sets.",
        "segmentation": {k: paired_seg(column(b, k) - column(a, k)) for k in ("dice", "iou", "hd95")},
        "auc_all": paired_auc(y, p0, p4),
        "auc_pure": paired_auc(y[pure], p0[pure], p4[pure]),
        "kvasir_dice": paired_seg(ext[m4] - ext[m0]),
        "oof_classification": {name: {k: v for k, v in summarize_classification(rows).items()
                                     if k in ("all", "pure")} for name, rows in oof.items()},
        "fold_values": values,
    }
    summary = []
    for model in MODELS:
        save_csv(OUT / model / "oof.csv", oof[model])
        row = {"model": model}
        for metric, numbers in values[model].items():
            row[metric] = f"{np.mean(numbers):.6f} ± {np.std(numbers, ddof=1):.6f}"
        summary.append(row)
    for key, test in {**stats["segmentation"], "kvasir_dice": stats["kvasir_dice"]}.items():
        summary[-1][key + "_vs_M0_p"] = test["wilcoxon"]["p"]
        for entry in ("mean_diff", "median_diff", "mean_ci95", "median_ci95"):
            summary[-1][key + "_vs_M0_" + entry] = test[entry]
    for key in ("auc_all", "auc_pure"):
        for entry in ("diff", "ci95", "p"):
            summary[-1]["oof_" + key + "_vs_M0_" + entry] = stats[key][entry]
    save_csv(OUT / "summary_table.csv", summary)
    write_json(OUT / "stats_tests.json", stats)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("fold_values", "oof_classification")},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1-final", action="store_true")
    if parser.parse_args().m1_final:
        m1_final()
    else:
        main()
