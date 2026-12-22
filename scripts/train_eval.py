"""Run the matched Fold pilot, or re-evaluate only the saved best checkpoints."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import cv2
    import torch
    import yaml

    from src.datasets.pilot_cache import prepare_cache
    from src.engine.loaders import make_loader, optimize
    from src.engine.trainer import evaluate, load_imagenet, train

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fold0_pilot.yaml")
    parser.add_argument("--model", help="Run only the named experiment in the configuration")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    names = [args.model] if args.model else list(cfg["experiments"])
    if not set(names) <= set(cfg["experiments"]):
        parser.error("Unknown experiment")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    run = cfg.get("run", f"fold{cfg['fold']}_pilot")
    if run not in (f"fold{cfg['fold']}_pilot", f"fold{cfg['fold']}_diag"):
        parser.error("Unexpected run directory")
    metrics = ROOT / "outputs" / "metrics" / run
    metrics.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ROOT / "outputs" / "checkpoints" / run
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for FP16 pilot")
    if not args.eval_only:
        weights = load_imagenet(cfg)
    cache_bytes = prepare_cache(cfg["size"])
    loader_file = metrics / "loader.json"
    loader_report = json.loads(loader_file.read_text()) if loader_file.exists() else {}
    if not args.eval_only:
        if "num_workers" in cfg:
            loader_report = {"num_workers": cfg["num_workers"], "cache_bytes": cache_bytes,
                             "validation_workers": 0, "config": cfg}
            loader_file.write_text(json.dumps(loader_report, indent=2), encoding="utf-8")
        elif loader_report.get("config") != cfg or loader_report.get("cache_bytes") != cache_bytes:
            loader_report = optimize(cfg, metrics)
        training = make_loader(cfg, loader_report["num_workers"])
    val = make_loader(cfg, 0, "val")
    external = make_loader(cfg, 0, "val", "kvasir")
    if not args.eval_only:
        train_ids = {r["sample_id"] for r in training.dataset.rows}
        if train_ids.intersection(r["sample_id"] for r in val.dataset.rows):
            raise ValueError("Overlapping BKAI image IDs")
    norm = [torch.tensor(x, device="cuda").view(1, 3, 1, 1) for x in
            ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    for name in names:
        checkpoint = checkpoint_dir / name / "best.pt"
        if not args.eval_only:
            train(cfg, name, weights, training, val, norm, checkpoint, metrics)
        evaluate(cfg, name, checkpoint, val, external, norm, metrics)


if __name__ == "__main__":
    main()
