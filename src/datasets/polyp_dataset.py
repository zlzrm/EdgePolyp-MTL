"""Load audited BKAI folds and Kvasir-SEG zero-shot pairs."""
import csv
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .bkai_mask import decode_bkai

ROOT = Path(__file__).resolve().parents[2]


class PolypDataset(Dataset):
    def __init__(self, dataset, size=352, split="val", fold=0, seed=42, root=ROOT):
        if dataset not in ("bkai", "kvasir") or size not in (256, 352):
            raise ValueError("Expected bkai or kvasir and 256 or 352")
        if split not in ("train", "val") or fold not in range(5):
            raise ValueError("Expected train or val and fold 0..4")
        if dataset == "kvasir" and split != "val":
            raise ValueError("Kvasir-SEG is reserved for zero-shot evaluation")
        self.root = Path(root)
        self.bkai = dataset == "bkai"
        name = "bkai_5fold.csv" if self.bkai else "kvasir_seg_index.csv"
        with (self.root / "data" / "processed" / name).open(encoding="utf-8-sig", newline="") as src:
            self.rows = list(csv.DictReader(src))
        if self.bkai:
            if {int(row["fold"]) for row in self.rows} != set(range(5)):
                raise ValueError("Re-run scripts/audit_bkai.py for zero-based folds")
            self.rows = [row for row in self.rows if (int(row["fold"]) == fold) == (split == "val")]
        transforms = [A.Resize(size, size, interpolation=cv2.INTER_LINEAR,
                               mask_interpolation=cv2.INTER_NEAREST)]
        if split == "train":
            transforms.extend([
                A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5), A.RandomBrightnessContrast(p=0.25),
            ])
        self.transform = A.Compose([*transforms, A.Normalize()], seed=seed)

    def __len__(self):
        return len(self.rows)

    def read_pair(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        with Image.open(self.root / row["mask"]) as annotation:
            if self.bkai:
                red, green = decode_bkai(np.asarray(annotation.convert("RGB")))
                mask = red | green
                label = int(row["neoplastic_present"])
                if label != int(red.any()) or int(row["has_non_neoplastic"]) != int(green.any()):
                    raise ValueError("Annotation disagrees with audited label")
            else:
                mask = np.asarray(annotation.convert("L")) >= 128
        return rgb, mask.astype(np.uint8)

    def __getitem__(self, index):
        rgb, mask = self.read_pair(index)
        pair = self.transform(image=rgb, mask=mask)
        item = {
            "image": torch.from_numpy(pair["image"].transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(pair["mask"]).unsqueeze(0).float(),
        }
        if self.bkai:
            item["target"] = torch.tensor([int(self.rows[index]["neoplastic_present"])], dtype=torch.float32)
        return item
