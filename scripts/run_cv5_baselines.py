"""WO-M4-05 training and fold-level restart. Reuse the M4-04 split, sampler and cache."""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from run_5fold_ablation import (
    CONFIG, ROOT, DATA, OUT as ARCHIVE, cohorts, csv_rows, digest, predictions, read,
)
from src.datasets.pilot_cache import prepare_cache
from src.engine.loaders import make_loader
from src.engine.metrics import image_metrics, save_predictions, segmentation, summarize_classification
from src.engine.trainer import (
    WEIGHT_SHA, evaluate, load_imagenet, prepare_batch, train, write_json,
)
from src.losses.mtl_loss import MTLLoss
from src.models.baselines import make_model

OUT = ROOT / "outputs/metrics/cv5_baselines"
CKPT = ROOT / "outputs/checkpoints/cv5_baselines"
M1 = "M1_plus_lbadd"
M0 = "M0_vanilla_mtl"
A1 = "A1_edgepolyp_256"
B1, B2, B3, B4, B5 = ("B1_unet_mv3", "B2_deeplabv3plus_mv3", "B3_ege_unet",
                       "B4_cls_mv3", "B5_cls_resnet50")
NAMES = (A1, B4, B1, B2, B3, B5)
RESNET = ROOT / "outputs/checkpoints/resnet50-11ad3fa6.pth"


def log(message):
    print(message, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        print(time.strftime("%Y-%m-%dT%H:%M:%S"), message, file=f)


class Online256:
    """Resize NHWC uint8 images and masks in memory after the deterministic cache transforms."""
    def __init__(self, loader):
        self.loader = loader
        self.dataset = loader.dataset
        self.num_workers = loader.num_workers
        self.sampler = loader.sampler

    def __iter__(self):
        for images, masks, ids in self.loader:
            x = F.interpolate(images.permute(0, 3, 1, 2), size=(256, 256), mode="bilinear",
                              align_corners=False).permute(0, 2, 3, 1)
            y = F.interpolate(masks[:, None], size=(256, 256), mode="nearest")[:, 0]
            yield x.pin_memory(), y.pin_memory(), ids


def load_initial(name, weights):
    if name == B3:
        return None, None
    if name == B5:
        if not RESNET.exists():
            from torchvision.models import ResNet50_Weights
            torch.hub.download_url_to_file(ResNet50_Weights.DEFAULT.url, str(RESNET),
                                           hash_prefix="11ad3fa6", progress=False)
        sha = digest(RESNET)
        if not sha.startswith("11ad3fa6"):
            raise ValueError("ResNet50 ImageNet V2 SHA256 mismatch")
        if name not in weights:
            weights[name] = torch.load(RESNET, map_location="cpu", weights_only=True)
        return weights[name], sha
    if "mv3" not in weights:
        weights["mv3"] = load_imagenet(CONFIG)
    return weights["mv3"], WEIGHT_SHA


def initialize(name, pretrained):
    model = make_model(name)
    if name == B3:
        return model, [{"params": model.parameters(), "lr": 1e-3}]
    if name in (B1, B2):
        encoder = model.encoder
        encoder.load_state_dict({k: pretrained[k] for k in encoder.state_dict()}, strict=True)
        slow = list(encoder.parameters())
    else:
        head = "classifier." if name == B4 else "fc."
        state = {k: v for k, v in pretrained.items() if not k.startswith(head)}
        missing, extra = model.load_state_dict(state, strict=False)
        if set(missing) != {head + "weight", head + "bias"} or extra:
            raise ValueError("Unexpected pretrained keys")
        slow = [v for k, v in model.named_parameters() if not k.startswith(head)]
    pretrained_ids = {id(p) for p in slow}
    fast = [p for p in model.parameters() if id(p) not in pretrained_ids]
    return model, [{"params": slow, "lr": CONFIG["encoder_lr"]}, {"params": fast, "lr": CONFIG["head_lr"]}]


def single_loss(output, criterion, mask, y, classification):
    if classification:
        return criterion.cls_loss(output.float(), y)
    if isinstance(output, tuple):
        # EGE-UNet intermediate scales 1/32 through 1/2. BCE + soft Dice for all masks.
        main, masks = output
        extra = sum(w * criterion.pixel_loss(m, mask) for w, m in zip((.1, .2, .3, .4, .5), masks))
        return criterion.pixel_loss(main, mask) + extra
    return criterion.pixel_loss(output, mask)


@torch.inference_mode()
def infer(model, loader, norm, classification, detailed=False):
    model.eval()
    rows, scores = [], []
    for images, masks, ids in loader:
        x, target = prepare_batch(images, masks, *norm)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            output = model(x)
        if not torch.isfinite(output).all().item():
            raise FloatingPointError("Nonfinite logits")
        prob = output.float().sigmoid()
        if not detailed:
            if classification:
                scores.append(prob.flatten())
            else:
                mask = prob >= .5
                den = mask.sum((1, 2, 3)) + target.sum((1, 2, 3))
                scores.append(torch.where(den == 0, 1., 2 * (mask * target).sum((1, 2, 3)) / den.clamp_min(1)))
            continue
        prob = prob.cpu().numpy()
        for i, idx in enumerate(ids.tolist()):
            item = loader.dataset.rows[idx]
            if classification:
                row = dict(image_id=item["sample_id"], y_true=int(item["neoplastic_present"]),
                           y_prob=float(prob[i, 0]), is_mixed=int(item["is_mixed"]))
            else:
                row = image_metrics(item, prob[i, 0], masks[i].numpy(), None)
            rows.append(row)
    if detailed:
        return rows
    scores = torch.cat(scores).cpu().numpy()
    if classification:
        return float(roc_auc_score([int(r["neoplastic_present"]) for r in loader.dataset.rows], scores))
    return float(scores.mean(dtype=np.float64))


def train_single(name, cfg, pretrained, sha, loader, val, norm, checkpoint, history_path, micro=16):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader.sampler.generator = torch.Generator().manual_seed(seed)
    cls = name in (B4, B5)
    model, groups = initialize(name, pretrained)
    torch.cuda.reset_peak_memory_stats()
    model.to(device="cuda", memory_format=torch.channels_last)
    labels = [int(r["neoplastic_present"]) for r in loader.dataset.rows]
    pos = sum(labels)
    weight = (len(labels) - pos) / pos
    targets = torch.tensor(labels, dtype=torch.float32, device="cuda").view(-1, 1)
    criterion = MTLLoss(pos_weight=weight, weighting_mode="fixed").cuda()
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], fused=True)
    warm = cfg["warmup_epochs"]
    linear = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / warm, total_iters=warm - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] - warm)
    schedule = torch.optim.lr_scheduler.SequentialLR(opt, [linear, cosine], milestones=[warm])
    scaler = torch.amp.GradScaler("cuda", init_scale=128, growth_interval=2000)
    metric = "val_cls_auc" if cls else "val_dice"
    history = dict(model=name, config=cfg, n_pos=pos, n_neg=len(labels) - pos, pos_weight_used=weight if cls else None,
                   pretrained_sha256=sha, selection=metric, epochs=[], micro_batch=micro,
                   gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    best = -1.
    for epoch in range(1, cfg["epochs"] + 1):
        loader.dataset.epoch.fill_(epoch)
        start = time.perf_counter()
        model.train()
        total = torch.zeros((), device="cuda")
        for images, masks, indices in loader:
            opt.zero_grad(set_to_none=True)
            for im, mask, ids in zip(images.split(micro), masks.split(micro), indices.split(micro)):
                x, target = prepare_batch(im, mask, *norm)
                y = targets[ids.cuda(non_blocking=True)]
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = single_loss(model(x), criterion, target, y, cls)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Nonfinite loss epoch {epoch}")
                scaler.scale(loss * (len(im) / len(images))).backward()
                total += loss.detach() * len(im)
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_norm"], error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
        score = infer(model, val, norm, cls)
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation score")
        entry = {"epoch": epoch, "loss": total.item() / len(labels), metric: score, "val_score": score,
                 "lr": [g["lr"] for g in opt.param_groups], "epoch_sec": time.perf_counter() - start}
        if score > best:
            best = score
            history["best_epoch"] = epoch
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), epoch=epoch, score=best, config=cfg), temp)
            temp.replace(checkpoint)
        history["epochs"].append(entry)
        history["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
        write_json(history_path, history)
        print(name, cfg["fold"], epoch, f"loss {entry['loss']:.5f} {metric} {score:.5f} {entry['epoch_sec']:.2f}s", flush=True)
        schedule.step()
    return history


def evaluate_single(name, cfg, checkpoint, val, ext, norm, folder):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["config"] != cfg:
        raise ValueError("Checkpoint configuration mismatch")
    model = make_model(name)
    model.load_state_dict(state["model"], strict=True)
    model.to(device="cuda", memory_format=torch.channels_last)
    cls = name in (B4, B5)
    a = infer(model, val, norm, cls, True)
    save_predictions(a, folder / "bkai.csv")
    ev = dict(model=name, best_epoch=state["epoch"], best_score=state["score"])
    if cls:
        ev["bkai_val_cls"] = summarize_classification(a)
    else:
        b = infer(model, ext, norm, False, True)
        save_predictions(b, folder / "kvasir.csv")
        ev.update(bkai_val_seg=segmentation(a), kvasir=segmentation(b))
    write_json(folder / "evaluation.json", ev)


def typed_rows(path, index, name, external=False):
    if name not in (B4, B5):
        return predictions(path, index, name == A1 and not external)
    rows = csv_rows(path)
    if len(rows) != len(index) or {r["image_id"] for r in rows} != set(index):
        raise ValueError("Classification IDs mismatch")
    for r in rows:
        truth = index[r["image_id"]]
        if r["y_true"] != truth["neoplastic_present"] or r["is_mixed"] != truth["is_mixed"]:
            raise ValueError("Classification labels mismatch")
        r.update(y_prob=float(r["y_prob"]), y_true=int(r["y_true"]), is_mixed=int(r["is_mixed"]))
        if not 0 <= r["y_prob"] <= 1:
            raise ValueError("Invalid probability")
    return sorted(rows, key=lambda r: r["image_id"])


def protocol(name, fold):
    cfg = {**CONFIG, "fold": fold, "size": 256 if name == A1 else 352,
           "index_sha256": [digest(DATA / p) for p in ("bkai_5fold.csv", "kvasir_seg_index.csv")],
           "experiments": {name: CONFIG["experiments"][M1] if name == A1 else {"baseline": name}}}
    if name == B3:
        cfg.update(encoder_lr=1e-3, head_lr=1e-3, backbone="EGE-UNet", pretrained_tag=None)
    if name == B5:
        cfg.update(backbone="resnet50", pretrained_tag="IMAGENET1K_V2")
    return cfg


def verify_history(name, cfg, folds, folder, checkpoint):
    h = read(folder / "history.json")
    pos = sum(int(r["neoplastic_present"]) for k, group in enumerate(folds)
              if k != cfg["fold"] for r in group.values())
    if (h["config"] != cfg or h["model"] != name or h["n_pos"] != pos or h["n_neg"] != 800 - pos
            or h["checkpoint_sha256"] != digest(checkpoint)
            or [e["epoch"] for e in h["epochs"]] != list(range(1, 51))):
        raise ValueError("Incomplete history")
    if name in (A1, B4, B5) and h["pos_weight_used"] != (800-pos)/pos:
        raise ValueError("Training weight mismatch")
    if name == B5 and not h["pretrained_sha256"].startswith("11ad3fa6"):
        raise ValueError("Weight mismatch")
    if name not in (B3, B5) and h["pretrained_sha256"] != WEIGHT_SHA:
        raise ValueError("ImageNet verification failed")
    if any(not math.isfinite(e["loss"]) or not 0 <= e["val_score"] <= 1 for e in h["epochs"]):
        raise ValueError("Nonfinite training results")
    best = max(h["epochs"], key=lambda e: e["val_score"])
    if best["epoch"] != h["best_epoch"]:
        raise ValueError("Invalid selection")
    return best


def verify_results(name, folder, best, validation, external):
    ev = read(folder / "evaluation.json")
    if ev["model"] != name or ev["best_epoch"] != best["epoch"] or ev["best_score"] != best["val_score"]:
        raise ValueError("Checkpoint score mismatch")
    a = typed_rows(folder / "bkai.csv", validation, name)
    b, scores = [], []
    if name not in (B4, B5):
        b = typed_rows(folder / "kvasir.csv", external, name, True)
        for rows, key in ((a, "bkai_val_seg"), (b, "kvasir")):
            for k, value in segmentation(rows).items():
                if not math.isclose(ev[key][k], value, abs_tol=1e-10):
                    raise ValueError("Segmentation mismatch")
        scores.append(ev["bkai_val_seg"]["mdice"])
    if name in (A1, B4, B5):
        if summarize_classification(a) != ev["bkai_val_cls"]:
            raise ValueError("Classification mismatch")
        scores.append(ev["bkai_val_cls"]["all"]["auc"])
    if abs(sum(scores) / len(scores) - ev["best_score"]) > 1e-5:
        raise ValueError("Best selection mismatch")
    return ev, a, b


def run(names, selected):
    OUT.mkdir(parents=True, exist_ok=True)
    original = {p.relative_to(ROOT).as_posix(): digest(p) for d in (ARCHIVE, CKPT.parent/"cv5_ablation")
                for p in d.rglob("*") if p.is_file() and p.name != "stats_tests_m1_final.json"}
    archive = OUT / "original_sha256.json"
    if archive.exists() and read(archive) != original:
        raise ValueError("Archived ablation results changed")
    if not archive.exists():
        write_json(archive, original)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    folds, external = cohorts()
    weights = {}
    norm = None
    failed = []
    for name in names:
        for fold in selected:
            cfg = protocol(name, fold)
            sub = Path(name) / f"fold_{fold}"
            folder = OUT / sub
            checkpoint = CKPT / sub / "best.pt"
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            invalid = (OSError, ValueError, KeyError, TypeError, IndexError)
            try:
                try:
                    best = verify_history(name, cfg, folds, folder, checkpoint)
                except invalid:
                    best = None
                if best:
                    try:
                        verify_results(name, folder, best, folds[fold], external)
                    except invalid:
                        log(f"REEVALUATE {sub}")
                    else:
                        log(f"SKIP {sub}")
                        continue
                if norm is None:
                    log(f"Cache bytes {prepare_cache(352)}")
                    norm = [torch.tensor(x, device="cuda").view(1, 3, 1, 1)
                            for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
                cache_cfg = dict(cfg, size=352)
                loader = make_loader(cache_cfg, cfg["num_workers"])
                val = make_loader(cache_cfg, 0, "val")
                ext = make_loader(cache_cfg, 0, "val", "kvasir")
                train_ids = {r["sample_id"] for r in loader.dataset.rows}
                if len(train_ids) != 800 or train_ids.intersection(folds[fold]):
                    raise ValueError("Invalid training split")
                if name == A1:
                    loader, val, ext = map(Online256, (loader, val, ext))
                if best is None:
                    log(f"TRAIN {sub}")
                    pretrained, sha = load_initial(name, weights)
                    if name == A1:
                        h = train(cfg, name, pretrained, loader, val, norm, checkpoint, folder)
                        (folder / f"{name}_history.json").replace(folder / "history.json")
                    else:
                        for micro in (16, 8, 4):
                            try:
                                h = train_single(name, cfg, pretrained, sha, loader, val, norm,
                                                 checkpoint, folder / "history.json", micro)
                                break
                            except torch.cuda.OutOfMemoryError:
                                log(f"OOM {sub} micro={micro}")
                                if micro == 4:
                                    raise
                            torch.cuda.empty_cache()
                    h["checkpoint_sha256"] = digest(checkpoint)
                    write_json(folder / "history.json", h)
                    best = verify_history(name, cfg, folds, folder, checkpoint)
                del loader
                if name == A1:
                    evaluate(cfg, name, checkpoint, val, ext, norm, folder)
                    for fn in ("bkai.csv", "kvasir.csv", "evaluation.json"):
                        (folder / f"{name}_{fn}").replace(folder / fn)
                else:
                    evaluate_single(name, cfg, checkpoint, val, ext, norm, folder)
                verify_results(name, folder, best, folds[fold], external)
                log(f"DONE {sub} best={best['epoch']} score={best['val_score']:.6f}")
            except Exception as exc:
                log(f"ERROR {sub} {type(exc).__name__}: {str(exc)[:250]}")
                failed.append(str(sub))
                if fold == 0:
                    break
    if failed:
        raise RuntimeError(f"Runs requiring attention: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", choices=NAMES)
    parser.add_argument("--fold", type=int, choices=range(5))
    args = parser.parse_args()
    run(args.model or NAMES, range(5) if args.fold is None else [args.fold])
