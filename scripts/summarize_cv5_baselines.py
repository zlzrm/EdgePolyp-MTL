"""Audit all six new experiments and compare them with the archived M1 and M0."""
from pathlib import Path
import numpy as np

from run_5fold_ablation import CKPT as ORIGINAL, config, verify_evaluation, verify_training
from run_cv5_baselines import (
    ARCHIVE, OUT, ROOT, CKPT, M0, M1, A1, B1, B2, B3, B4, B5, cohorts, digest, protocol,
    read, verify_history, verify_results,
)
from src.engine.trainer import write_json
from src.engine.metrics import HD_POLICY
from summarize_cv5_stats import CLS, SEG, average_external, paired_subset, save_csv


def check_archive():
    files = read(OUT / "original_sha256.json")
    for path, sha in files.items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"Archive hash mismatch: {path}")
    return len(files)


def metrics(ev):
    values = {}
    for prefix, section in (("bkai", "bkai_val_seg"), ("kvasir", "kvasir")):
        if section in ev:
            values.update({f"{prefix}_{k}": ev[section][k] for k in SEG})
    if "bkai_val_cls" in ev:
        for prefix, key in (("bkai_cls", "all"), ("bkai_pure", "pure")):
            values.update({f"{prefix}_{k}": ev["bkai_val_cls"][key][k] for k in CLS})
    return values


def collect_model(name, folds, external):
    old = name in (M0, M1)
    records, oof, ext = [], [], []
    for i, index in enumerate(folds):
        sub = Path(name) / f"fold_{i}"
        folder = (ARCHIVE if old else OUT) / sub
        checkpoint = (ORIGINAL if old else CKPT) / sub / "best.pt"
        if list(checkpoint.parent.iterdir()) != [checkpoint]:
            raise ValueError(f"Check checkpoint directory {sub}")
        if old:
            best = verify_training(folder, checkpoint, config(name, i), name, folds)
            ev, a, b = verify_evaluation(folder, name, best, index, external)
        else:
            best = verify_history(name, protocol(name, i), folds, folder, checkpoint)
            ev, a, b = verify_results(name, folder, best, index, external)
        record = dict(fold=i, best_epoch=ev["best_epoch"], metrics=metrics(ev))
        if b:
            for dataset, section in (("bkai", "bkai_val_seg"), ("kvasir", "kvasir")):
                record[dataset + "_small_n"] = ev[section]["small_polyp_count"]
            ext.append(b)
        if "bkai_val_cls" in ev:
            record["pure_n"] = ev["bkai_val_cls"]["pure"]["n"]
        records.append(record)
        oof.extend(dict(r, fold=i) for r in a)
    if len(oof) != 1000 or len({r["image_id"] for r in oof}) != 1000:
        raise ValueError("Incomplete OOF")
    if "pure_n" in records[0] and sum(r["pure_n"] for r in records) != 951:
        raise ValueError("Wrong pure subset")
    summary = {}
    for key in records[0]["metrics"]:
        v = [r["metrics"][key] for r in records]
        if not np.isfinite(v).all():
            raise ValueError(f"Invalid {key} {name}")
        summary[key] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
    return (dict(size=256 if name == A1 else 352, summary=summary, folds=records),
            sorted(oof, key=lambda r: r["image_id"]), average_external(ext) if ext else None)


def main():
    report = dict(archive_hashes_verified=check_archive(), folds=5, ddof=1, threshold=0.5,
                  small="GT fraction <0.05 at evaluation resolution", hd95_pixels=HD_POLICY,
                  note="Image-level exploratory tests, no multiplicity correction. Validation folds used for selection.",
                  models={}, tests={})
    folds, external = cohorts()
    methods = read(ARCHIVE / "stats_tests_m1_final.json")
    report["methods"] = {k: v for k, v in methods.items() if k not in (M0, "M4_edgepolyp_proposed")}
    rows = []
    for name in (M1, A1, M0, B1, B2, B3, B4, B5):
        model, oof, ext = collect_model(name, folds, external)
        report["models"][name] = model
        if name == M1:
            ref, kref = oof, ext
        if name in (B1, B2, B3):
            report["tests"][name] = dict(bkai=paired_subset(ref, oof, classification=False),
                                         kvasir=paired_subset(kref, ext, classification=False))
        if name in (B4, B5):
            report["tests"][name] = dict(bkai=paired_subset(ref, oof, segmentation=False))
        row = dict(model=name, size=model["size"])
        for k, v in model["summary"].items():
            row[k] = f"{v['mean']:.6f} ± {v['sd']:.6f}"
        for dataset, tests in report["tests"].get(name, {}).items():
            for metric, result in tests.items():
                key = f"M1_minus_model_{dataset}_{metric}"
                row[key + "_diff"] = result.get("diff", result.get("mean_diff"))
                row[key + "_ci_low"], row[key + "_ci_high"] = result.get("ci95", result.get("mean_ci95"))
                row[key + "_p"] = result["p"] if "p" in result else result["wilcoxon"]["p"]
        print(name, row.get("bkai_mdice"), row.get("bkai_cls_auc"), row.get("kvasir_mdice"), flush=True)
        rows.append(row)
    keys = dict.fromkeys(k for row in rows for k in row)
    save_csv(OUT / "master_comparison.csv", [{**keys, **r} for r in rows])
    write_json(OUT / "master_comparison.json", report)


if __name__ == "__main__":
    main()
