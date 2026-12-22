"""Lossless pre-resized image/mask pairs. Workers share the OS file cache."""
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .bkai_mask import RULE
from .polyp_dataset import PolypDataset, ROOT


def cache_pair(dataset, i, size):
    rgb, mask = dataset.read_pair(i)
    image = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    # OpenCV stores BGR. WebP quality above 100 selects lossless encoding.
    ok, encoded = cv2.imencode(".webp", image[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
    valid, binary = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok or not valid:
        raise IOError("Cache encoding failed")
    if not (np.array_equal(cv2.imdecode(encoded, 1)[:, :, ::-1], image)
            and np.array_equal(cv2.imdecode(binary, 0), mask)):
        raise ValueError(f"Cache round-trip mismatch at {i}")
    return encoded, binary


def prepare_cache(size=352):
    folder = ROOT / "data" / "processed" / f"cache_{size}"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("bkai", "kvasir"):
        source = PolypDataset(name, size)
        if name == "bkai":
            source.rows.extend(PolypDataset(name, size, "train").rows)
        stamp = hashlib.sha256(f"{size} {RULE}".encode())
        for row in source.rows:
            stamp.update(json.dumps(row, sort_keys=True).encode())
            for key in ("image", "mask"):
                stat = (ROOT / row[key]).stat()
                stamp.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
        index = folder / f"{name}.json"
        data = folder / f"{name}.bin"
        if index.exists() and data.exists():
            previous = json.loads(index.read_text(encoding="utf-8"))
            if previous["stamp"] == stamp.hexdigest() and previous["bytes"] == data.stat().st_size:
                continue
        offsets = {}
        temp = data.with_suffix(".bin.tmp")
        try:
            with temp.open("wb") as stream, ThreadPoolExecutor(max_workers=4) as pool:
                pairs = pool.map(lambda i: cache_pair(source, i, size), range(len(source)))
                for i, (image, mask) in enumerate(pairs):
                    sample = source.rows[i]["sample_id"]
                    if sample in offsets:
                        raise ValueError("Duplicate sample ID")
                    offsets[sample] = (stream.tell(), image.size, mask.size)
                    stream.write(image)
                    stream.write(mask)
                    if (i + 1) % 250 == 0:
                        print(name, i + 1, "verified pairs", flush=True)
            meta = {"stamp": stamp.hexdigest(), "offsets": offsets, "bytes": temp.stat().st_size}
            index.unlink(missing_ok=True)
            temp.replace(data)
            index.write_text(json.dumps(meta), encoding="utf-8")
        finally:
            temp.unlink(missing_ok=True)
    total = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
    if total >= 300_000_000:
        raise ValueError(f"Cache exceeded 300 MB: {total}")
    return total


class CachedPairs(Dataset):
    def __init__(self, dataset, size, split, fold, seed):
        self.rows = PolypDataset(dataset, size, split, fold, seed).rows
        self.training = split == "train"
        self.seed = seed
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        folder = ROOT / "data" / "processed" / f"cache_{size}"
        self.path = folder / f"{dataset}.bin"
        self.offsets = json.loads(self.path.with_suffix(".json").read_text())["offsets"]
        self.buffer = None

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        # Windows spawn must reopen the mapping instead of pickling its contents.
        return {**self.__dict__, "buffer": None}

    def __getitem__(self, i):
        if self.buffer is None:
            self.buffer = np.memmap(self.path, mode="r", dtype=np.uint8)
        row = self.rows[i]
        start, rgb_len, mask_len = self.offsets[row["sample_id"]]
        middle = start + rgb_len
        image = cv2.imdecode(self.buffer[start:middle], 1)[:, :, ::-1]
        mask = cv2.imdecode(self.buffer[middle:middle + mask_len], 0)
        if self.training:
            rng = random.Random(self.seed + int(self.epoch) * len(self) + i)
            if rng.random() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                image, mask = image[::-1], mask[::-1]
            if rng.random() < 0.5:
                k = rng.randrange(4)
                image, mask = np.rot90(image, k), np.rot90(mask, k)
            if rng.random() < 0.25:
                alpha = rng.uniform(0.8, 1.2)
                beta = rng.uniform(-0.2, 0.2) * 255
                lut = np.clip(np.arange(256) * alpha + beta, 0, 255).astype(np.uint8)
                image = cv2.LUT(np.ascontiguousarray(image), lut)
        return torch.from_numpy(image.copy()), torch.from_numpy(mask.copy()), i


if __name__ == "__main__":
    cv2.setNumThreads(1)
    print("Verified cache bytes:", prepare_cache())
