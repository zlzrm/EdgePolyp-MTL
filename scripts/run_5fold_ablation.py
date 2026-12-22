"""Run full five-fold ablations. Resume at completed training or evaluation boundaries."""
import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = yaml.safe_load((ROOT / "configs/ablation_5fold.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "outputs/metrics/cv5_ablation"
CKPT = ROOT / "outputs/checkpoints/cv5_ablation"
DATA = ROOT / "data/processed"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cohorts():
    groups = []
    for filename in ("bkai_5fold.csv", "kvasir_seg_index.csv"):
        rows = csv_rows(DATA / filename)
        index = {r["sample_id"]: r for r in rows}
        if len(rows) != 1000 or len(index) != 1000 or len({r["image"] for r in rows}) != 1000:
            raise ValueError(f"Invalid image index {filename}")
        groups.append(index)
    bkai, external = groups
    folds = [{k: r for k, r in bkai.items() if int(r["fold"]) == i} for i in range(5)]
    if any(len(group) != 200 for group in folds):
        raise ValueError("Expected 5 disjoint validation sets of 200 images")
    return folds, external


def config(name, fold):
    return {**CONFIG, "fold": fold, "experiments": {name: CONFIG["experiments"][name]},
            "index_sha256": [digest(DATA / p) for p in ("bkai_5fold.csv", "kvasir_seg_index.csv")]}


def predictions(path, index, labelled):
    rows = csv_rows(path)
    if len(rows) != len(index) or {r["image_id"] for r in rows} != set(index):
        raise ValueError(f"Incorrect image IDs in {path.name}")
    for r in rows:
        for key in ("dice", "iou", "mae", "area_ratio", "hd95"):
            r[key] = float(r[key])
            if not 0 <= r[key] <= (math.hypot(351, 351) + 1e-8 if key == "hd95" else 1):
                raise ValueError(f"Invalid {key}")
        r["empty_prediction"] = int(r["empty_prediction"])
        if labelled:
            truth = index[r["image_id"]]
            if r["y_true"] != truth["neoplastic_present"] or r["is_mixed"] != truth["is_mixed"]:
                raise ValueError("OOF label mismatch")
            r["y_true"], r["is_mixed"] = int(r["y_true"]), int(r["is_mixed"])
            r["y_prob"] = float(r["y_prob"])
            if not 0 <= r["y_prob"] <= 1:
                raise ValueError("Invalid class probability")
    return sorted(rows, key=lambda r: r["image_id"])


def verify_training(folder, checkpoint, cfg, name, folds):
    from src.engine.trainer import WEIGHT_SHA

    history = read(folder / f"{name}_history.json")
    epochs = history["epochs"]
    pos = sum(int(r["neoplastic_present"]) for k, group in enumerate(folds)
              if k != cfg["fold"] for r in group.values())
    if (history["config"] != cfg or history["model"] != name or not history["pretrained_weights_loaded"]
            or history["pretrained_sha256"] != WEIGHT_SHA or history["pos_weight_used"] != (800-pos)/pos
            or history["n_pos"] != pos or history["n_neg"] != 800-pos
            or [e["epoch"] for e in epochs] != list(range(1, cfg["epochs"] + 1))):
        raise ValueError("Training incomplete or protocol changed")
    for e in epochs:
        if not all(math.isfinite(e[k]) for k in ("loss", "seg", "cls", "edge", "val_dice", "val_cls_auc")):
            raise ValueError("Nonfinite epoch record")
        if e["val_score"] != (e["val_dice"] + e["val_cls_auc"]) / 2:
            raise ValueError("Joint score mismatch")
        w = e["effective_weights"]
        if cfg["experiments"][name]["weighting_mode"] == "bounded_uw":
            if not (0 < w["cls"] <= w["seg"] and w["edge"] == 0.2):
                raise ValueError("Bounded UW constraint violation")
    best = max(epochs, key=lambda e: e["val_score"])
    if history["best_epoch"] != best["epoch"] or history.get("checkpoint_sha256") != digest(checkpoint):
        raise ValueError("Checkpoint mismatch")
    return best


def verify_evaluation(folder, name, best, validation, external):
    from src.engine.metrics import segmentation, summarize_classification

    ev = read(folder / "evaluation.json")
    if (ev["model"] != name or ev["best_epoch"] != best["epoch"] or ev["best_score"] != best["val_score"]
            or ev["effective_weights"] != best["effective_weights"]):
        raise ValueError("Evaluation mismatch")
    a = predictions(folder / "bkai.csv", validation, True)
    b = predictions(folder / "kvasir.csv", external, False)
    for stats, recorded in ((segmentation(a), ev["bkai_val_seg"]), (segmentation(b), ev["kvasir"])):
        for k, value in stats.items():
            if not math.isclose(recorded[k], value, abs_tol=1e-10):
                raise ValueError(f"CSV mismatch for {k}")
    if summarize_classification(a) != ev["bkai_val_cls"]:
        raise ValueError("CSV mismatch for classification")
    if abs((ev["bkai_val_seg"]["mdice"] + ev["bkai_val_cls"]["all"]["auc"]) / 2 - best["val_score"]) > 1e-5:
        raise ValueError("Best score mismatch")
    return ev, a, b


def log(event):
    print(event, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        print(datetime.now(timezone.utc).isoformat(), event, file=f)


def run(models, selected_folds):
    import cv2
    import torch
    from src.datasets.pilot_cache import prepare_cache
    from src.engine.loaders import make_loader
    from src.engine.trainer import evaluate, load_imagenet, train, write_json

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    folds, external = cohorts()
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "archive_sha256.json"
    hashes = {p.relative_to(ROOT).as_posix(): digest(p)
              for parent in (OUT.parent, CKPT.parent) for run_name in ("fold0_diag", "fold0_pilot")
              for p in (parent / run_name).rglob("*") if p.is_file()}
    if archive.exists() and read(archive) != hashes:
        raise ValueError("Original Fold 0 archives changed")
    if not archive.exists():
        write_json(archive, hashes)
    weights = norm = ext_loader = None
    invalid = (OSError, ValueError, KeyError, TypeError, IndexError)
    for fold in selected_folds:
        training = validation = None
        for name in models:
            cfg = config(name, fold)
            sub = Path(name) / f"fold_{fold}"
            folder, checkpoint = OUT / sub, CKPT / sub / "best.pt"
            folder.mkdir(parents=True, exist_ok=True)
            try:
                try:
                    best = verify_training(folder, checkpoint, cfg, name, folds)
                except invalid as exc:
                    best = None
                    if (folder / f"{name}_history.json").exists():
                        log(f"RESTART {sub}: {exc}")
                if best:
                    try:
                        verify_evaluation(folder, name, best, folds[fold], external)
                    except invalid as exc:
                        log(f"RE-EVALUATE {sub}: {exc}")
                    else:
                        log(f"SKIP {sub} verified")
                        continue
                if norm is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError("CUDA required")
                    log(f"Cache bytes: {prepare_cache(cfg['size'])}")
                    norm = [torch.tensor(x, device="cuda").view(1, 3, 1, 1)
                            for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
                    ext_loader = make_loader(cfg, 0, "val", "kvasir")
                if validation is None:
                    validation = make_loader(cfg, 0, "val")
                    training = make_loader(cfg, cfg["num_workers"])
                    train_ids = {r["sample_id"] for r in training.dataset.rows}
                    val_ids = {r["sample_id"] for r in validation.dataset.rows}
                    if val_ids != set(folds[fold]) or train_ids & val_ids or len(train_ids) != 800:
                        raise ValueError("Invalid fold or overlapping samples")
                if not best:
                    if weights is None:
                        weights = load_imagenet(cfg)
                    log(f"TRAIN {sub} from ImageNet")
                    history = train(cfg, name, weights, training, validation, norm, checkpoint, folder)
                    history["checkpoint_sha256"] = digest(checkpoint)
                    write_json(folder / f"{name}_history.json", history)
                    best = verify_training(folder, checkpoint, cfg, name, folds)
                evaluate(cfg, name, checkpoint, validation, ext_loader, norm, folder)
                for suffix in ("bkai.csv", "kvasir.csv", "evaluation.json"):
                    (folder / f"{name}_{suffix}").replace(folder / suffix)
                verify_evaluation(folder, name, best, folds[fold], external)
                log(f"DONE {sub} best_epoch={best['epoch']}")
            except Exception as exc:
                log(f"ERROR {sub} {type(exc).__name__}: {exc}")
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(CONFIG["experiments"]))
    parser.add_argument("--fold", type=int, choices=range(5))
    args = parser.parse_args()
    run([args.model] if args.model else list(CONFIG["experiments"]),
        [args.fold] if args.fold is not None else range(5))
