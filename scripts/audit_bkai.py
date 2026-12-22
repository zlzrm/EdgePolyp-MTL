"""Audit extracted NeoPolyp-Small annotations and stratify labeled training images."""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.bkai_mask import RULE, decode_bkai

SEED = 42
FOLDS = 5
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
CLASSES = ("no_lesion", "neoplastic_only", "non_neoplastic_only", "both")
MASK_TOKENS = {"gt", "mask", "masks", "labels", "label", "annotation", "annotations",
               "groundtruth", "truth", "segmentation", "traingt", "testgt"}


def inventory(folder):
    groups = defaultdict(dict)
    errors = Counter()
    if not folder.is_dir():
        return groups, errors
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        relative = path.relative_to(folder)
        if any(part.startswith(".") or part in {"__MACOSX", "kvasir-seg"} for part in relative.parts):
            continue
        tokens = set(re.findall(r"[a-z]+", relative.parent.as_posix().lower()))
        train = bool(tokens & {"train", "training", "traingt", "trainimages", "trainmasks"})
        test = bool(tokens & {"test", "testing", "testgt", "testimages", "testmasks"})
        if train == test:
            errors["ambiguous_split"] += 1
            continue
        split = "train" if train else "test"
        stem = path.stem.lower()
        sample = re.sub(r"[_-](mask|gt|label)$", "", stem)
        mask = sample != stem or bool(tokens & (MASK_TOKENS | {"trainmasks", "testmasks"}))
        group = groups[split + ("_masks" if mask else "_images")]
        if sample in group:
            errors["duplicate_ids"] += 1
        else:
            group[sample] = path
    return groups, errors


def inspect_mask(path, colors, formats, pixels):
    with Image.open(path) as mask:
        formats[f"{mask.format}/{mask.mode}"] += 1
        rgb = np.asarray(mask.convert("RGB"))
        size = mask.size
    # Count exact RGB triplets before assigning colors to the official classes.
    packed = rgb[:, :, 0].astype(np.uint32) << 16
    packed |= rgb[:, :, 1].astype(np.uint32) << 8
    packed |= rgb[:, :, 2]
    values, counts = np.unique(packed, return_counts=True)
    colors.update(dict(zip(values.tolist(), counts.tolist())))
    red, green = decode_bkai(rgb, stats=pixels)
    foreground = red | green
    ambiguous = (rgb.max(axis=2) >= 128) & ~foreground
    edge = cv2.morphologyEx(
        foreground.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
    ).astype(bool)
    noncanonical = (packed != 0) & (packed != 0xFF0000) & (packed != 0x00FF00)
    pixels.update({
        "total": packed.size, "red": int(red.sum()), "green": int(green.sum()),
        "edge": int(edge.sum()), "noncanonical": int(noncanonical.sum()),
        "edge_noncanonical": int((edge & noncanonical).sum()),
        "ambiguous": int(ambiguous.sum()),
    })
    # Reject solid unsupported regions, allowing isolated compression transitions.
    unsupported = cv2.erode(ambiguous.astype(np.uint8), np.ones((3, 3), np.uint8))
    return size, int(red.sum()), int(green.sum()), int(unsupported.sum())


def stratify(rows):
    rng = random.Random(SEED)
    offset = 0
    for label in CLASSES:
        stratum = [row for row in rows if row["class"] == label]
        rng.shuffle(stratum)
        # Carry the remainder across strata to balance small classes and total sizes.
        for row in stratum:
            row["fold"] = offset % FOLDS
            offset += 1


def audit(root=ROOT):
    data = root / "data"
    raw = data / "raw" / "bkai-igh-neopolyp"
    output = data / "manifests" / "bkai_audit.json"
    csv_path = data / "processed" / "bkai_5fold.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    groups, errors = inventory(raw)
    archive_present = raw.is_dir() and any(
        p.is_file() and p.suffix.lower() in {".zip", ".7z", ".rar", ".gz", ".tar"}
        for p in raw.rglob("*")
    )
    report = {
        "status": "WAITING_USER_BKAI_DOWNLOAD",
        "num_train_images": None, "num_train_masks": None,
        "num_test_images": None, "num_test_masks": None,
        "class_distribution": None, "mask_color_summary": None,
        "seed": SEED, "fold_count": FOLDS, "five_fold_csv_created": False,
        "archive_present": archive_present, "errors": {},
        "encoding": RULE, "fold_ids": list(range(FOLDS)),
        "classification_rule": "neoplastic_present = has_neoplastic, including mixed images",
        "label_source": "https://bkai.ai/research/bkai-igh-neopolyp-small-a-dataset-for-fine-grained-polyp-segmentation/",
        "label_basis": "Endoscopist annotation. Histopathology correspondence unverified.",
    }
    rows = []
    if groups or errors:
        report["status"] = "FAILED"
        report["splits"] = {}
        for split in ("train", "test"):
            images, masks = groups[split + "_images"], groups[split + "_masks"]
            report[f"num_{split}_images"] = len(images)
            report[f"num_{split}_masks"] = len(masks)
            unpaired = images.keys() ^ masks.keys()
            if unpaired and (split == "train" or masks):
                errors[split + "_unpaired"] += len(unpaired)
            colors = Counter()
            formats = Counter()
            pixels = Counter()
            labels = Counter()
            unknown_pixels = 0
            for sample, mask_path in masks.items():
                try:
                    size, red, green, unknown = inspect_mask(mask_path, colors, formats, pixels)
                    label = CLASSES[int(red > 0) + 2 * int(green > 0)]
                    unknown_pixels += unknown
                    if unknown:
                        errors[split + "_unsupported_color_masks"] += 1
                        continue
                    if sample not in images:
                        continue
                    with Image.open(images[sample]) as image:
                        image.load()
                        if image.size != size:
                            errors[split + "_size_mismatch"] += 1
                            continue
                except (OSError, ValueError, SyntaxError):
                    errors[split + "_decode_failure"] += 1
                    continue
                labels[label] += 1
                if split == "train":
                    rows.append({
                        "sample_id": sample, "image": images[sample].relative_to(root).as_posix(),
                        "mask": mask_path.relative_to(root).as_posix(), "class": label,
                        "has_neoplastic": int(red > 0), "has_non_neoplastic": int(green > 0),
                        "is_mixed": int(red > 0 and green > 0), "neoplastic_present": int(red > 0),
                        "red_pixels": red, "green_pixels": green,
                    })
            summary = {
                "unique_rgb": len(colors), "unrecognized_pixels": unknown_pixels,
                "top_rgb_hex_pixel_counts": {f"#{v:06X}": n for v, n in colors.most_common(30)},
                "encoding": RULE, "formats": dict(formats), "pixel_counts": dict(pixels),
                "edge_definition": "3x3 morphological gradient of the foreground union",
                "edge_fraction": pixels["edge"] / max(1, pixels["total"]),
                "noncanonical_edge_fraction": pixels["edge_noncanonical"] / max(1, pixels["edge"]),
                "ambiguous_fraction": pixels["ambiguous"] / max(1, pixels["total"]),
                "ambiguous_rule": "Bright, no dominant red/green. Exclude from foreground and flag solid 3x3 regions.",
            } if masks else None
            report["splits"][split] = {
                "mask_color_summary": summary,
                "class_distribution": {k: labels[k] for k in CLASSES} if masks else None,
                "classified_images": sum(labels.values()),
            }
        report.update(report["splits"]["train"])
        if len(rows) < FOLDS:
            errors["insufficient_training_pairs"] += 1
        if groups["train_images"].keys() & groups["test_images"].keys():
            errors["shared_train_test_ids"] += 1
        if not errors:
            stratify(rows)
            temp = csv_path.with_suffix(".csv.tmp")
            with temp.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(csv_path)
            report["five_fold_csv_created"] = True
            report["status"] = "READY"
            report["validation_counts"] = {
                str(i): dict(Counter(row["class"] for row in rows if row["fold"] == i))
                for i in range(FOLDS)
            }
    if not report["five_fold_csv_created"]:
        csv_path.unlink(missing_ok=True)
    report["errors"] = dict(errors)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    return report


if __name__ == "__main__":
    result = audit()
    print(result["status"])
    if result["status"] == "FAILED":
        print(result["errors"])
        raise SystemExit(1)
