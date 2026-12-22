"""Check decoded raw pixels and build a zero-shot evaluation index."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image(path, is_mask):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        histogram = None
        if is_mask:
            gray = np.asarray(image.convert("L"))
            histogram = np.bincount(gray.ravel(), minlength=256)
        return image.size, histogram


def audit():
    root = DATA / "raw" / "kvasir-seg"
    if (root / "Kvasir-SEG").is_dir():
        root = root / "Kvasir-SEG"
    files = {}
    sizes = {}
    resolutions = {}
    damaged = []
    totals = np.zeros(256, dtype=np.int64)
    mask_stats = {}
    for kind in ("images", "masks"):
        files[kind] = {
            p.name: p for p in (root / kind).iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        }
        sizes[kind] = {}
        counts = Counter()
        for name, path in sorted(files[kind].items()):
            try:
                (width, height), histogram = read_image(path, kind == "masks")
            except (OSError, ValueError, SyntaxError) as error:
                damaged.append({"file": f"{kind}/{name}", "error": type(error).__name__})
                continue
            sizes[kind][name] = (width, height)
            counts[f"{width}x{height}"] += 1
            if histogram is not None:
                totals += histogram
                values = np.flatnonzero(histogram)
                mask_stats[name] = {
                    "mask_min": int(values[0]), "mask_max": int(values[-1]),
                    "strict_0_255": not histogram[1:255].any(),
                    "foreground_pixels_ge_128": int(histogram[128:].sum()),
                }
        resolutions[kind] = dict(sorted(counts.items()))

    images, masks = set(files["images"]), set(files["masks"])
    mismatch = []
    rows = []
    for name in sorted(sizes["images"].keys() & sizes["masks"].keys()):
        width, height = sizes["images"][name]
        if sizes["masks"][name] != (width, height):
            mismatch.append(name)
            continue
        rows.append({
            "sample_id": Path(name).stem,
            "image": files["images"][name].relative_to(ROOT).as_posix(),
            "mask": files["masks"][name].relative_to(ROOT).as_posix(),
            "width": width, "height": height, **mask_stats[name],
        })
    paired = bool(images) and images == masks and not damaged and not mismatch
    values = np.flatnonzero(totals).tolist()
    report = {
        "status": "READY" if paired else "FAILED",
        "source": "https://datasets.simula.no/downloads/kvasir-seg.zip",
        "purpose": "zero-shot segmentation only",
        "num_images": len(images), "num_masks": len(masks),
        "paired_ok": paired, "valid_pairs": len(rows),
        "missing_masks": sorted(images - masks), "missing_images": sorted(masks - images),
        "size_mismatches": mismatch, "damaged_files": damaged,
        "resolutions_width_x_height": resolutions,
        "mask_grayscale": {
            "range": [values[0], values[-1]] if values else None,
            "unique_values": len(values), "histogram_0_to_255": totals.tolist(),
            "strict_binary_0_255": bool(values) and set(values) <= {0, 255},
            "masks_with_intermediate_values": sum(not s["strict_0_255"] for s in mask_stats.values()),
            "evaluation_rule": "grayscale >= 128",
            "empty_after_threshold": sum(s["foreground_pixels_ge_128"] == 0 for s in mask_stats.values()),
        },
    }
    dest = DATA / "processed" / "kvasir_seg_index.csv"
    if paired:
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".csv.tmp")
        with temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(dest)
    else:
        dest.unlink(missing_ok=True)
    output = DATA / "manifests" / "kvasir_seg_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    return report


if __name__ == "__main__":
    result = audit()
    print({k: result[k] for k in ("status", "num_images", "num_masks", "valid_pairs")})
    print({k: v for k, v in result["mask_grayscale"].items() if not k.startswith("histogram")})
    print({k: Counter(v).most_common(5) for k, v in result["resolutions_width_x_height"].items()})
    if result["status"] != "READY":
        raise SystemExit(1)
