"""Benchmark the actual augmented Fold train loader including pinned transfers."""
import json
import statistics
import time

import cv2
import torch
from torch.utils.data import DataLoader

from src.datasets.pilot_cache import CachedPairs, ROOT, prepare_cache


def init_worker(worker_id):
    cv2.setNumThreads(1)


def make_loader(config, workers, split="train", dataset="bkai"):
    pairs = CachedPairs(dataset, config["size"], split, config["fold"], config["seed"])
    return DataLoader(
        pairs, batch_size=config["batch_size"], shuffle=split == "train",
        num_workers=workers, persistent_workers=workers > 0, worker_init_fn=init_worker,
        pin_memory=config["pin_memory"], generator=torch.Generator().manual_seed(config["seed"]),
    )


def measure_loader(config, workers):
    loader = make_loader(config, workers)
    times = []
    for epoch in range(3):
        loader.dataset.epoch.fill_(epoch)
        torch.cuda.synchronize()
        start = time.perf_counter()
        count = 0
        for images, masks, indices in loader:
            images.cuda(non_blocking=True)
            masks.cuda(non_blocking=True)
            indices.cuda(non_blocking=True)
            count += len(images)
        torch.cuda.synchronize()
        if count != len(loader.dataset):
            raise RuntimeError("Incomplete loader benchmark")
        times.append(time.perf_counter() - start)
    return {"workers": workers, "cold_sec": times[0], "warm_sec": times[1:],
            "warm_mean_sec": statistics.mean(times[1:])}


def optimize(config, metrics_dir):
    cv2.setNumThreads(1)
    size_bytes = prepare_cache(config["size"])
    trials = []
    for workers in config["worker_candidates"]:
        result = measure_loader(config, workers)
        print(result, flush=True)
        trials.append(result)
    best = min(trials, key=lambda x: x["warm_mean_sec"])
    report = {
        "config": config, "cache_bytes": size_bytes, "num_workers": best["workers"],
        "train_loader_trials": trials, "validation_workers": 0,
    }
    (metrics_dir / "loader.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import yaml

    config = yaml.safe_load((ROOT / "configs/fold0_pilot.yaml").read_text())
    output = ROOT / "outputs/metrics" / f"fold{config['fold']}_pilot"
    output.mkdir(parents=True, exist_ok=True)
    optimize(config, output)
