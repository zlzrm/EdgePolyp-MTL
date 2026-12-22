"""M4 smoke run. Use the audited real split when present and never save weights."""
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.polyp_dataset import PolypDataset
from src.losses.mtl_loss import MTLLoss
from src.models.edgepolyp_mtl import EdgePolypMTL

BATCH = 8
SEED = 42


def synthetic_batches():
    for _ in range(5):
        yield {
            "image": torch.randn(BATCH, 3, 352, 352, device="cuda"),
            "mask": (torch.rand(BATCH, 1, 352, 352, device="cuda") > 0.8).float(),
            "target": torch.randint(0, 2, (BATCH, 1), device="cuda").float(),
        }


def train_epoch(model, criterion, loader, optimizer, scaler):
    model.train()
    total = 0.0
    count = updates = 0
    for step, batch in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        images = batch["image"].cuda()
        masks, labels = batch["mask"].cuda(), batch["target"].cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            output = model(images)
            loss = criterion(output, masks, labels)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        scaler.scale(loss).backward()
        initial_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updates += int(scaler.get_scale() >= initial_scale)
        total += loss.item() * len(images)
        count += len(images)
        if step % 25 == 0:
            print(f"Step {step}, running loss {total / count:.5f}", flush=True)
    if updates == 0:
        raise RuntimeError("No optimizer update completed")
    return {"train_loss": total / count, "num_train": count, "steps": step, "updates": updates}


@torch.inference_mode()
def evaluate(model, loader, criterion=None):
    model.eval()
    count = 0
    dice = iou = correct = total_loss = 0.0
    for batch in loader:
        images, target = batch["image"].cuda(), batch["mask"].cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            output = model(images)
        logits = output["seg_logits"]
        if not (torch.isfinite(logits).all() and torch.isfinite(output["cls_logits"]).all()):
            raise FloatingPointError("Nonfinite evaluation output")
        pred = (logits >= 0).flatten(1)
        truth = target.bool().flatten(1)
        intersection = (pred & truth).sum(1)
        union = (pred | truth).sum(1)
        dice += ((2 * intersection + 1e-6) / (union + intersection + 1e-6)).sum().item()
        iou += ((intersection + 1e-6) / (union + 1e-6)).sum().item()
        if criterion is not None:
            labels = batch["target"].cuda()
            loss = criterion(output, target, labels)["loss"]
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite validation loss")
            total_loss += loss.item() * len(images)
            correct += ((output["cls_logits"] >= 0) == labels.bool()).sum().item()
        count += len(images)
    result = {"n": count, "dice": dice / count, "iou": iou / count}
    if criterion is not None:
        result.update(loss=total_loss / count, accuracy=correct / count)
    return result


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    raw = ROOT / "data" / "raw" / "bkai-igh-neopolyp"
    audit_path = ROOT / "data" / "manifests" / "bkai_audit.json"
    status = json.loads(audit_path.read_text(encoding="utf-8"))["status"] if audit_path.is_file() else None
    if status != "READY" and raw.is_dir() and any(raw.rglob("*.*")):
        raise RuntimeError("Run scripts/audit_bkai.py and resolve its findings before training")
    real = status == "READY"
    report = {
        "mode": "REAL_BKAI_FOLD0" if real else "SYNTHETIC_ONLY",
        "seed": SEED, "device": torch.cuda.get_device_name(), "batch_size": BATCH,
        "size": 352, "amp_fp16": True, "pretrained": False, "epochs": [],
        "optimizer": "AdamW", "lr": 0.001, "pos_weight": None, "uncertainty": True,
        "epoch_time_sec": [], "loss_finite": True, "kvasir_zeroshot_check": "SKIPPED",
        "evaluation": "Mean per-image Dice/IoU at 352x352, probability >=0.5. Validation excludes auxiliary boundary.",
    }
    if real:
        train = PolypDataset("bkai", split="train", fold=0)
        val = PolypDataset("bkai", split="val", fold=0)
        training_ids = {row["sample_id"] for row in train.rows}
        if training_ids.intersection(row["sample_id"] for row in val.rows):
            raise ValueError("Fold overlap")
        train_loader = DataLoader(train, batch_size=BATCH, shuffle=True)
        val_loader = DataLoader(val, batch_size=BATCH)
        print(f"Fold 0: train={len(train)}, val={len(val)}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    model = EdgePolypMTL().cuda()
    criterion = MTLLoss().cuda()
    optimizer = torch.optim.AdamW([
        {"params": model.parameters()}, {"params": criterion.parameters(), "weight_decay": 0.0},
    ], lr=report["lr"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    for epoch in range(2 if real else 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        metrics = train_epoch(model, criterion, train_loader if real else synthetic_batches(), optimizer, scaler)
        torch.cuda.synchronize()
        metrics["train_sec"] = time.perf_counter() - start
        if real:
            metrics["val"] = evaluate(model, val_loader, criterion)
            torch.cuda.synchronize()
            report["epoch_time_sec"].append(round(time.perf_counter() - start, 3))
        metrics["log_var"] = criterion.log_var.detach().cpu().tolist()
        report["epochs"].append(metrics)
        print(f"Run {epoch + 1}: {metrics}", flush=True)
    if real:
        kvasir = PolypDataset("kvasir")
        indices = random.Random(SEED).sample(range(len(kvasir)), 50)
        samples = Subset(kvasir, indices)
        report["kvasir"] = evaluate(model, DataLoader(samples, batch_size=BATCH))
        report["kvasir"]["indices"] = indices
        report["kvasir_zeroshot_check"] = "PASS"
    report["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
    report["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)
    destination = ROOT / "outputs" / "metrics" / "smoke_train_m4.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(destination)
    print(report["mode"], report["peak_vram_mib"], report["kvasir_zeroshot_check"])


if __name__ == "__main__":
    main()
