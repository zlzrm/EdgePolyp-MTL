"""Reproduce the exact validation minibatch of every selected image and export F4 Grad-CAM."""
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

from benchmark_all_models import trained
from run_cv5_baselines import ARCHIVE, CONFIG, M0, M1, ROOT, cohorts, digest, predictions
from src.datasets.pilot_cache import CachedPairs
from src.engine.metrics import image_metrics
from src.engine.trainer import prepare_batch, write_json

DEST = ROOT / "outputs/qualitative/m1_cases"


def select():
    folds, external = cohorts()
    oof, ext = {}, {}
    for model in (M1, M0):
        oof[model], ext[model] = {}, {}
        for k, fold in enumerate(folds):
            folder = ARCHIVE / model / f"fold_{k}"
            for row in predictions(folder / "bkai.csv", fold, True):
                oof[model][row["image_id"]] = dict(row, fold=k)
            for row in predictions(folder / "kvasir.csv", external, False):
                ext[model].setdefault(row["image_id"], []).append(row)
        if len(oof[model]) != 1000 or len(ext[model]) != 1000:
            raise ValueError("Incomplete coverage")
    chosen = []
    used = set()

    def add_bkai(group, rule, sample):
        key = sample["image_id"]
        used.add(key)
        chosen.append(dict(group=group, rule=rule, dataset="bkai", image_id=key, fold=sample["fold"],
                           M1=sample, M0=oof[M0][key]))

    rows = sorted(oof[M1].values(), key=lambda row: row["image_id"])
    for label in (1, 0):
        for small in (False, True):
            candidates = [r for r in rows if r["y_true"] == label and not r["is_mixed"]
                          and (r["area_ratio"] < .05) == small and r["dice"] >= .90
                          and abs(label - r["y_prob"]) <= .10]
            best = max(candidates, key=lambda r: r["dice"] + 1 - abs(label - r["y_prob"]))
            add_bkai("bkai_success", "pure, Dice and correct-class probability >=0.90, max sum", best)
    add_bkai("bkai_failure", "minimum Dice", min(rows, key=lambda r: r["dice"]))
    small = [r for r in rows if r["area_ratio"] < .05 and r["image_id"] not in used]
    add_bkai("bkai_failure", "lowest remaining small Dice, prefer empty on ties",
             min(small, key=lambda r: (r["dice"], -r["empty_prediction"])))
    add_bkai("bkai_failure", "highest remaining wrong-class probability",
             max((r for r in rows if r["image_id"] not in used and (r["y_prob"] >= .5) != r["y_true"]),
                 key=lambda r: abs(r["y_true"] - r["y_prob"])))
    external_cases = []
    for key in sorted(external):
        a, b = ([r["dice"] for r in ext[m][key]] for m in (M1, M0))
        ma, mb = float(np.mean(a)), float(np.mean(b))
        k = min(range(5), key=lambda i: abs(a[i]-ma) + abs(b[i]-mb))
        external_cases.append(dict(image_id=key, dataset="kvasir", fold=k, mean_gain=ma-mb,
                                   mean_M1=ma, mean_M0=mb, dice_M1=a, dice_M0=b,
                                   M1=ext[M1][key][k], M0=ext[M0][key][k]))
    for group, rule, key in (("kvasir_gain", "maximum mean gain", lambda r: -r["mean_gain"]),
                             ("kvasir_failure", "minimum mean M1 Dice", lambda r: r["mean_M1"])):
        for case in sorted(external_cases, key=key)[:2]:
            chosen.append(dict(case, group=group, rule=rule))
    if len({r["image_id"] for r in chosen}) != 11:
        raise ValueError("Nonunique cases")
    return chosen


def gradcam(model, x, positive):
    # Differentiate the predicted class logit with respect to the shared stride-32 feature map.
    f4 = model.encoder(x)[-1]
    score = model.classifier(f4, None).sum()
    grad, = torch.autograd.grad(score if positive else -score, f4)
    signed = (grad.mean((-2, -1), keepdim=True) * f4).sum(dim=1)[0].detach().cpu().numpy()
    raw = np.maximum(0., signed)
    if not np.isfinite(raw).all() or raw.shape != (11, 11) or np.ptp(raw) <= 0:
        raise ValueError("Degenerate F4 Grad-CAM")
    return raw, cv2.resize(raw / raw.max(), (352, 352), interpolation=cv2.INTER_LINEAR)


def save(path, arr):
    if not cv2.imwrite(str(path), arr) or not np.array_equal(cv2.imread(str(path), -1), arr):
        raise IOError(path.name)


def overlay(image, mask, color):
    out = image.copy()
    out[mask] = .6 * out[mask] + .4 * np.array(color)
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(out, contours, -1, color, 1, cv2.LINE_AA)
    return out


def panel(img, title):
    out = cv2.copyMakeBorder(img, 33, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 29, 24))
    cv2.putText(out, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .56, (250, 250, 250), 1, cv2.LINE_AA)
    return out


def render(case, models, dataset, norm):
    key = case["image_id"]
    index = next(i for i, row in enumerate(dataset.rows) if row["sample_id"] == key)
    item = dataset.rows[index]
    if case["dataset"] == "bkai" and int(item["fold"]) != case["fold"]:
        raise ValueError("OOF mismatch")
    batch = CONFIG["batch_size"]
    start = index // batch * batch
    images, masks, _ = default_collate([dataset[i] for i in range(start, min(start+batch, len(dataset)))])
    x, _ = prepare_batch(images, masks, *norm)
    j = index - start
    truth = masks[j].numpy().astype(bool)
    image = images[j].numpy()[:, :, ::-1].copy()
    out = DEST / case["group"] / key
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / item["image"]
    original = out / ("original" + source.suffix)
    shutil.copyfile(source, original)
    if digest(source) != digest(original):
        raise IOError("Original copy mismatch")
    save(out / "gt.png", truth.astype(np.uint8) * 255)
    panels = [panel(image, "Input"), panel(overlay(image, truth, (105, 212, 90)), "Ground truth")]
    for name in ("M0", "M1"):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            result = models[name](x)
        pred = result["seg_logits"][j, 0].float().sigmoid().cpu().numpy()
        prob = float(result["cls_logits"].float().sigmoid()[j, 0])
        score = image_metrics(item, pred, truth, prob)
        record = case[name]
        for field in ("dice", "iou", "area_ratio", "hd95", "y_prob"):
            if score[field] is not None and not np.isclose(score[field], record[field], rtol=0, atol=1e-7):
                raise ValueError(f"{key} {name} {field} replay mismatch {score[field]} vs {record[field]}")
        binary = pred >= .5
        save(out / f"{name}.png", binary.astype(np.uint8) * 255)
        panels.append(panel(overlay(image, binary, (30, 165, 255)), f"{name}   Dice {score['dice']:.4f}"))
    positive = prob >= .5
    raw, cam = gradcam(models["M1"], x[j:j+1], positive)
    np.save(out / "gradcam_f4.npy", raw)
    heat = cv2.applyColorMap(np.rint(cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    save(out / "heatmap.png", heat)
    blend = cv2.addWeighted(image, .55, heat, .45, 0)
    save(out / "gradcam.png", blend)
    panels.append(panel(blend, f"F4 Grad-CAM   target {int(positive)}"))
    save(out / "comparison.png", np.hstack(panels))
    case.update(directory=out.relative_to(DEST).as_posix(), original=original.name, replay_verified=True,
                gradcam_target=int(positive), gradcam_peak=float(raw.max()), m1_probability=prob)
    print(case["group"], key, case["fold"], record["dice"], flush=True)


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cases = select()
    norm = [torch.tensor(values, device="cuda").view(1, 3, 1, 1)
            for values in ((.485, .456, .406), (.229, .224, .225))]
    for k in sorted({c["fold"] for c in cases}):
        models = {n: trained(m, k).to(device="cuda", memory_format=torch.channels_last)
                  for n, m in (("M0", M0), ("M1", M1))}
        for case in cases:
            if case["fold"] == k:
                render(case, models, CachedPairs(case["dataset"], 352, "val", k, 42), norm)
    write_json(DEST / "cases_manifest.json", dict(cases=cases, gradcam_verified=True,
               rules="Image ID ascending breaks ties. Small: GT area <5%. Mask/probability threshold 0.5.",
               inference="Original validation batch AMP replay. BKAI held-out fold. GT green, predictions orange.",
               external="Rank by per-image mean over five folds. Display fold nearest both means by L1, then lowest fold.",
               gradcam="FP32 predicted-class signed logit gradient at M1 F4. ReLU, per-image peak normalization. Kvasir classification is unlabeled."))


if __name__ == "__main__":
    main()
