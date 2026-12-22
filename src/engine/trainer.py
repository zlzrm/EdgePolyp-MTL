"""Train matched models and retain only the highest joint validation score."""
import hashlib
import io
import json
import random
import shutil
import statistics
import subprocess
import time

import numpy as np
import thop
import timm
import torch
from sklearn.metrics import roc_auc_score

from src.datasets.polyp_dataset import ROOT
from src.engine.metrics import (
    HD_POLICY, image_metrics, save_predictions, segmentation, summarize_classification,
)
from src.losses.mtl_loss import MTLLoss
from src.models.edgepolyp_mtl import EdgePolypMTL

WEIGHT_NAME = "mobilenetv3_large_100_ra-f55367f5.pth"
WEIGHT_SHA = "f55367f56f62fa6115a03033835fd60ef3094a1e0fdce6f38a5c97cbab27295f"
WEIGHT_URL = "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/" + WEIGHT_NAME


def write_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_imagenet(config):
    tag = config["backbone"] + "." + config["pretrained_tag"]
    cfg = timm.get_pretrained_cfg(tag)
    if not cfg or cfg.num_classes != 1000 or not cfg.url.endswith(WEIGHT_NAME):
        raise ValueError(f"No verified ImageNet weights configured for {tag}")
    local = ROOT / "outputs" / "checkpoints" / WEIGHT_NAME
    if local.is_file():
        blob = local.read_bytes()
    else:
        blob = subprocess.check_output([
            shutil.which("curl.exe") or "curl", "--fail", "--silent", "--show-error", "--http1.1",
            "--location", "--proto", "=https", "--proto-redir", "=https",
            "--max-time", "180", "--max-filesize", "30000000", WEIGHT_URL,
        ])
    if hashlib.sha256(blob).hexdigest() != WEIGHT_SHA:
        raise ValueError("ImageNet SHA256 mismatch. No random initialization fallback.")
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    full = timm.create_model(tag, pretrained=False)
    full.load_state_dict(state, strict=True)
    # The published file stores BatchNorm counters as floats. Compare in the
    # destination dtype, keeping all learned tensors under exact verification.
    loaded = full.state_dict()
    for key, value in loaded.items():
        expected = state[key]
        if key.endswith(".num_batches_tracked"):
            expected = expected.to(value.dtype)
        if not torch.equal(value, expected):
            raise RuntimeError(f"ImageNet verification failed at {key}")
    print("Verified ImageNet weights", tag, WEIGHT_SHA, flush=True)
    return loaded


def prepare_batch(images, masks, mean, std):
    images = images.cuda(non_blocking=True).permute(0, 3, 1, 2).float()
    images = (images / 255.0 - mean) / std
    return images, masks.cuda(non_blocking=True).unsqueeze(1).float()


def configure_optimizer(model, loss_fn, cfg):
    groups = [
        {"params": model.encoder.parameters(), "lr": cfg["encoder_lr"]},
        {"params": list(model.decoder.parameters()) + list(model.classifier.parameters()),
         "lr": cfg["head_lr"]},
    ]
    if loss_fn.log_var is not None:
        groups.append({"params": loss_fn.parameters(), "lr": cfg["head_lr"], "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], fused=True)
    warm = cfg["warmup_epochs"]
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warm, total_iters=warm - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"] - warm)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warm])
    return optimizer, scheduler


def train_epoch(model, criterion, loader, optimizer, scaler, labels, norm, max_norm):
    model.train()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    accumulated = torch.zeros(4, device="cuda")
    for images, masks, indices in loader:
        x, target = prepare_batch(images, masks, *norm)
        y = labels[indices.cuda(non_blocking=True)]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            losses = criterion(model(x), target, y)
        if not torch.isfinite(losses["loss"]).item():
            raise FloatingPointError("Nonfinite loss")
        scaler.scale(losses["loss"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
        scaler.step(optimizer)
        criterion.project_weights()
        scaler.update()
        accumulated += torch.stack([losses[k].detach() for k in ("loss", "seg", "edge", "cls")]) * len(x)
    return dict(zip(("loss", "seg", "edge", "cls"), (accumulated / len(loader.dataset)).tolist()))


@torch.inference_mode()
def validate(model, loader, norm):
    model.eval()
    stats = []
    for images, masks, indices in loader:
        x, target = prepare_batch(images, masks, *norm)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x)
        pred = out["seg_logits"].float().sigmoid() >= 0.5
        intersection = (pred * target).sum((1, 2, 3))
        denominator = pred.sum((1, 2, 3)) + target.sum((1, 2, 3))
        dice = torch.where(denominator == 0, 1.0, 2 * intersection / denominator.clamp_min(1))
        prob = out["cls_logits"].float().sigmoid().flatten()
        finite = torch.isfinite(out["seg_logits"]).flatten(1).all(1) & torch.isfinite(out["cls_logits"]).flatten()
        stats.append(torch.stack([dice, prob, finite], dim=1))
    result = torch.cat(stats).cpu().numpy()
    if not result[:, 2].all():
        raise FloatingPointError("Nonfinite validation logits")
    y = [int(row["neoplastic_present"]) for row in loader.dataset.rows]
    auc = float(roc_auc_score(y, result[:, 1]))
    dice = float(result[:, 0].mean(dtype=np.float64))
    return {"val_dice": dice, "val_cls_auc": auc, "val_score": (dice + auc) / 2,
            "val_positive_predictions": int((result[:, 1] >= 0.5).sum())}


def train(cfg, name, pretrained, train_loader, val_loader, norm, checkpoint, metrics_dir):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Keep shuffling independent of Windows worker creation and model initialization.
    train_loader.sampler.generator = torch.Generator().manual_seed(seed)
    args = cfg["experiments"][name].copy()
    loss_args = {key: args.pop(key) for key in
                 ("uncertainty", "weighting_mode", "edge_loss_weight", "cls_loss_weight") if key in args}
    model = EdgePolypMTL(backbone=cfg["backbone"], **args)
    encoder = model.encoder.body
    encoder.load_state_dict({k: pretrained[k] for k in encoder.state_dict()}, strict=True)
    if not all(torch.equal(value, pretrained[key]) for key, value in encoder.state_dict().items()):
        raise RuntimeError("Encoder weight verification failed")
    torch.cuda.reset_peak_memory_stats()
    model.to(device="cuda", memory_format=torch.channels_last)
    targets = [int(r["neoplastic_present"]) for r in train_loader.dataset.rows]
    n_pos = sum(targets)
    n_neg = len(targets) - n_pos
    if min(n_neg, n_pos) == 0:
        raise ValueError("Both classes required in training fold")
    labels = torch.tensor(targets, device="cuda", dtype=torch.float32).view(-1, 1)
    criterion = MTLLoss(pos_weight=n_neg / n_pos, **loss_args).cuda()
    optimizer, scheduler = configure_optimizer(model, criterion, cfg)
    scaler = torch.amp.GradScaler("cuda", init_scale=128, growth_interval=2000)
    report = {
        "config": cfg, "model": name, "pretrained_weights_loaded": True,
        "pretrained_sha256": WEIGHT_SHA, "source": WEIGHT_URL,
        "encoder_tensors_verified": len(encoder.state_dict()),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "timm": timm.__version__,
        "n_pos": n_pos, "n_neg": n_neg, "pos_weight_used": n_neg / n_pos,
        "train_workers": train_loader.num_workers, "epochs": [],
    }
    history = metrics_dir / f"{name}_history.json"
    best = -1.0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, cfg["epochs"] + 1):
        train_loader.dataset.epoch.fill_(epoch)
        torch.cuda.synchronize()
        start = time.perf_counter()
        values = {"epoch": epoch, "lr": [g["lr"] for g in optimizer.param_groups]}
        values.update(train_epoch(model, criterion, train_loader, optimizer, scaler,
                                  labels, norm, cfg["max_norm"]))
        values.update(validate(model, val_loader, norm))
        torch.cuda.synchronize()
        values["epoch_sec"] = time.perf_counter() - start
        effective = criterion.effective_weights(model.decoder.edge_head is not None)
        values["effective_weights"] = effective
        if criterion.log_var is not None:
            values["weights"] = [effective["seg"], effective["cls"]]
        if values["val_score"] > best:
            best = values["val_score"]
            report["best_epoch"] = epoch
            temp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(),
                        "epoch": epoch, "score": best, "model_args": args,
                        "effective_weights": effective, "config": cfg}, temp)
            temp.replace(checkpoint)
        report["epochs"].append(values)
        report["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["avg_epoch_time_sec"] = statistics.mean(e["epoch_sec"] for e in report["epochs"])
        write_json(history, report)
        print(f"{name} {epoch:02d} loss {values['loss']:.4f} Dice {values['val_dice']:.4f} "
              f"AUC {values['val_cls_auc']:.4f} positive {values['val_positive_predictions']} "
              f"best {report['best_epoch']} time {values['epoch_sec']:.2f}s", flush=True)
        scheduler.step()
    return report


@torch.inference_mode()
def predict(model, loader, norm):
    rows = []
    for images, masks, indices in loader:
        x, _ = prepare_batch(images, masks, *norm)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            output = model(x)
        if not all(torch.isfinite(t).all().item() for t in output.values()):
            raise FloatingPointError("Nonfinite evaluation logits")
        scores = output["seg_logits"].float().sigmoid().cpu().numpy()
        cls = output["cls_logits"].float().sigmoid().cpu().numpy()
        for i, index in enumerate(indices.tolist()):
            row = loader.dataset.rows[index]
            rows.append(image_metrics(row, scores[i, 0], masks[i].numpy(), float(cls[i, 0])))
    if len(rows) != len(loader.dataset) or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated evaluation IDs")
    return rows


def evaluate(cfg, name, checkpoint, val_loader, external, norm, metrics_dir):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["config"] != cfg:
        raise ValueError("Checkpoint does not match this run")
    model = EdgePolypMTL(backbone=cfg["backbone"], **saved["model_args"])
    model.load_state_dict(saved["model"], strict=True)
    deploy = model.to_deploy()
    params = sum(p.numel() for p in deploy.parameters())
    dummy = torch.zeros(1, 3, cfg["size"], cfg["size"])
    macs, _ = thop.profile(deploy, inputs=(dummy,), verbose=False)
    model = model.to_deploy().to(device="cuda", memory_format=torch.channels_last)
    val_rows = predict(model, val_loader, norm)
    ext_rows = predict(model, external, norm)
    save_predictions(val_rows, metrics_dir / f"{name}_bkai.csv")
    save_predictions(ext_rows, metrics_dir / f"{name}_kvasir.csv")
    effective = saved.get("effective_weights")
    if effective is None:
        weights = saved["criterion"].get("log_var")
        seg, cls = torch.exp(-weights.clamp(-5, 5)).tolist() if weights is not None else [1, 1]
        effective = {"seg": seg, "edge": seg if saved["model_args"]["use_lbadd"] else 0, "cls": cls}
    report = {
        "model": name, "best_epoch": saved["epoch"], "best_score": saved["score"],
        "params_m": params / 1e6, "thop_macs": int(macs), "gflops": 2 * macs / 1e9,
        "loss_weights_seg_cls": [effective["seg"], effective["cls"]],
        "effective_weights": effective,
        "bkai_val_seg": segmentation(val_rows), "bkai_val_cls": summarize_classification(val_rows),
        "kvasir": segmentation(ext_rows), "hd95_policy": HD_POLICY,
        "mae_policy": "Mean absolute probability error against binary ground truth",
        "classification_policy": ">=0.5 primary. Youden threshold fitted on all validation images for diagnosis.",
    }
    score = (report["bkai_val_seg"]["mdice"] + report["bkai_val_cls"]["all"]["auc"]) / 2
    if abs(score - saved["score"]) > 1e-5:
        raise ValueError(f"Reloaded score {score} differs from stored {saved['score']}")
    write_json(metrics_dir / f"{name}_evaluation.json", report)
    print(name, "best checkpoint evaluated", report, flush=True)
    return report
