"""Audit the archived pilot before training and compare matched Fold 0 runs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "outputs/metrics/fold0_pilot"
DIAG = ROOT / "outputs/metrics/fold0_diag"
AUDIT = DIAG / "trajectory_audit.json"
BASELINES = ["vanilla_mtl", "edgepolyp_mtl"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hashes(directory):
    result = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            with p.open("rb") as stream:
                result[p.relative_to(directory).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def audit():
    if AUDIT.exists():
        if read(AUDIT)["pilot_sha256"] != hashes(PILOT):
            raise ValueError("Archived pilot has changed")
        return
    DIAG.mkdir(parents=True, exist_ok=True)
    report = {"pilot_sha256": hashes(PILOT), "models": {}}
    for model in BASELINES:
        history = read(PILOT / f"{model}_history.json")
        epochs = history["epochs"]
        assert [e["epoch"] for e in epochs] == list(range(1, 51))
        item = {"best_epoch": history["best_epoch"]}
        for key in ("val_dice", "val_cls_auc"):
            peak = max(epochs, key=lambda e: e[key])
            item["max_" + key] = {"epoch": peak["epoch"], key: peak[key]}
        item["comparison"] = [e for e in epochs if e["epoch"] in (27, 40)]
        report["models"][model] = item
        if model == "edgepolyp_mtl":
            raw_epochs = epochs
    report["raw_uw_trajectory"] = {}
    for e in raw_epochs:
        if e["epoch"] in (1, 10, 27, 40, 50):
            seg, cls = e["weights"]
            report["raw_uw_trajectory"][e["epoch"]] = {
                "seg_with_edge": seg, "cls": cls, "cls_over_seg": cls / seg}
    files = ["src/models/edgepolyp_mtl.py", "src/losses/mtl_loss.py", "src/engine/trainer.py"]
    report["original_source_sha256"] = {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}
    report["lbadd"] = {
        "modified": False, "gate": "Conv2d(32,64,1), default PyTorch initialization, no zero init",
        "fusion": "x + x * sigmoid(gate(boundary(levels[0])))",
        "note": "Residual gain in [1,2], not exactly identity at initialization. No suppressive gate."}
    report["raw_uw"] = {
        "edge_loss_weight": 1.0, "init_log_var": [0, 0],
        "formula": "exp(-s_seg)*(L_seg+L_edge)+s_seg+exp(-s_cls)*L_cls+s_cls",
        "bounds": "s = clamp(log_var,-5,5) independently",
        "selection": "max((val_dice + val_cls_auc)/2)",
        "limitation": "Loss coefficients do not measure gradient norms or directions."}
    with AUDIT.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)


def verify_predictions(folder, name, dataset, summary, reference):
    with (folder / f"{name}_{dataset}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = {r["image_id"]: (r["area_ratio"], r["y_true"], r["is_mixed"]) for r in rows}
    if len(labels) != len(rows) or labels != reference.setdefault(dataset, labels):
        raise ValueError(f"Sample mismatch: {name} {dataset}")
    small = [r for r in rows if float(r["area_ratio"]) < 0.05]
    if (len(rows), len(small)) != (summary["n"], summary["small_polyp_count"]):
        raise ValueError("Mask count mismatch")
    for key, column in (("mdice", "dice"), ("miou", "iou"), ("hd95", "hd95"),
                        ("mae", "mae"), ("small_polyp_mdice", "dice")):
        group = small if key == "small_polyp_mdice" else rows
        value = math.fsum(float(r[column]) for r in group) / len(group)
        if not math.isclose(summary[key], value, abs_tol=1e-10):
            raise ValueError(f"{name} {dataset}: {key} mismatch")
    return rows


def verify_classification(rows, summary):
    for group, stats in summary.items():
        subset = [r for r in rows if not group.endswith("pure") or r["is_mixed"] == "0"]
        pos = [float(r["y_prob"]) for r in subset if r["y_true"] == "1"]
        neg = [float(r["y_prob"]) for r in subset if r["y_true"] == "0"]
        cutoff = stats["threshold"]
        tp = sum(p >= cutoff for p in pos)
        tn = sum(p < cutoff for p in neg)
        errors = len(subset) - tp - tn
        # Check ROC AUC by pairwise ordering, including half credit for ties.
        auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
        checks = dict(n=len(subset), auc=auc, acc=(tp + tn) / len(subset),
                      sensitivity=tp / len(pos), specificity=tn / len(neg),
                      balanced_acc=(tp / len(pos) + tn / len(neg)) / 2,
                      macro_f1=tp / (2 * tp + errors) + tn / (2 * tn + errors))
        for key, value in checks.items():
            if not math.isclose(stats[key], value, abs_tol=1e-10):
                raise ValueError(f"{group} {key} mismatch")


def comparison_row(folder, name, baseline, reference):
    history = read(folder / f"{name}_history.json")
    ev = read(folder / f"{name}_evaluation.json")
    epochs = history["epochs"]
    cfg = history["config"]
    experiment = cfg["experiments"][name]
    mode = experiment.get("weighting_mode", "raw_uw" if experiment.get("uncertainty") else "fixed")
    for key in ("pretrained_sha256", "pos_weight_used", "n_pos", "n_neg", "train_workers", "torch", "timm"):
        if history[key] != baseline[key]:
            raise ValueError(f"Pilot mismatch: {name} {key}")
    for key in baseline["config"].keys() - {"worker_candidates", "experiments"}:
        if cfg[key] != baseline["config"][key]:
            raise ValueError(f"Configuration mismatch: {name} {key}")
    if not history["pretrained_weights_loaded"] or [e["epoch"] for e in epochs] != list(range(1, 51)):
        raise ValueError(f"Incomplete training: {name}")
    for e, pilot in zip(epochs, baseline["epochs"]):
        if (e["lr"][:2] != pilot["lr"][:2] or not math.isfinite(e["loss"])
                or e["val_score"] != (e["val_dice"] + e["val_cls_auc"]) / 2):
            raise ValueError(f"Invalid epoch record: {name} {e['epoch']}")
        if mode == "bounded_uw":
            w = e["effective_weights"]
            if not (0 < w["cls"] <= w["seg"] and w["edge"] == 0.2):
                raise ValueError(f"Weight bound violated at epoch {e['epoch']}")
    best = max(epochs, key=lambda e: e["val_score"])
    if not (history["best_epoch"] == ev["best_epoch"] == best["epoch"]
            and abs(ev["best_score"] - best["val_score"]) < 1e-8):
        raise ValueError(f"Selection mismatch: {name}")
    images = verify_predictions(folder, name, "bkai", ev["bkai_val_seg"], reference)
    verify_classification(images, ev["bkai_val_cls"])
    verify_predictions(folder, name, "kvasir", ev["kvasir"], reference)
    row = dict(model=name, use_lbadd=experiment["use_lbadd"], use_omf=experiment["use_omf"],
               detach_mask=experiment["detach_mask"], weighting_mode=mode,
               best_epoch=best["epoch"], best_score=ev["best_score"],
               params_m=ev["params_m"], gflops_352=ev["gflops"])
    for label, e in (("best", best), ("final", epochs[-1])):
        seg, cls = e.get("weights", [1, 1])
        edge = seg if experiment["use_lbadd"] else 0.0
        weights = e.get("effective_weights", {"seg": seg, "cls": cls, "edge": edge})
        if label == "best" and [weights["seg"], weights["cls"]] != ev["loss_weights_seg_cls"]:
            raise ValueError(f"Checkpoint weights mismatch: {name}")
        for task in ("seg", "edge", "cls"):
            row[f"{label}_w_{task}"] = weights[task]
    for prefix, stats in (("bkai", ev["bkai_val_seg"]), ("kvasir", ev["kvasir"]),
                          ("bkai_cls", ev["bkai_val_cls"]["all"]),
                          ("bkai_pure", ev["bkai_val_cls"]["pure"])):
        row.update({f"{prefix}_{k}": v for k, v in stats.items()})
    return row


def compare():
    cfg = yaml.safe_load((ROOT / "configs/fold0_diag.yaml").read_text(encoding="utf-8"))
    if read(DIAG / "loader.json")["cache_bytes"] != read(PILOT / "loader.json")["cache_bytes"]:
        raise ValueError("Cache size differs from pilot")
    checkpoints = ROOT / "outputs/checkpoints/fold0_diag"
    expected = {checkpoints / name / "best.pt" for name in cfg["experiments"]}
    if {p for p in checkpoints.rglob("*") if p.is_file()} != expected:
        raise ValueError("Expected exactly four best.pt files")
    baseline = read(PILOT / "vanilla_mtl_history.json")
    reference = {}
    rows = [comparison_row(PILOT, n, baseline, reference) for n in BASELINES]
    rows.extend(comparison_row(DIAG, n, baseline, reference) for n in cfg["experiments"])
    if len(reference["bkai"]) != 200 or len(reference["kvasir"]) != 1000:
        raise ValueError("Unexpected evaluation cohort size")
    for ext in ["csv", "json"]:
        path = DIAG / f"comparison_summary.{ext}"
        temp = path.with_suffix(f".{ext}.tmp")
        with temp.open("w", encoding="utf-8", newline="") as f:
            if ext == "csv":
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            else:
                json.dump(rows, f, indent=2, allow_nan=False)
        temp.replace(path)
    for r in rows:
        print(r["model"], r["best_epoch"], r["bkai_mdice"], r["bkai_cls_auc"],
              r["bkai_cls_balanced_acc"], r["kvasir_mdice"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Verify and compare all six runs")
    args = parser.parse_args()
    audit()
    if args.compare:
        compare()
