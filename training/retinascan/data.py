"""PyTorch datasets built from the CSV manifests that prepare_data.py writes."""
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from . import augment as A

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_manifests(paths):
    dfs = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not dfs:
        raise SystemExit(f"No manifests found among: {paths}")
    df = pd.concat(dfs, ignore_index=True)
    if "group" not in df.columns:
        df["group"] = df["path"] if "path" in df.columns else df["image"]
    df["group"] = df["group"].fillna("").astype(str)
    return df


def split(df, val_frac=0.15, seed=0):
    """Patient-level split: everything with the same 'group' lands on the same side."""
    def bucket(g):
        h = hashlib.md5(f"{seed}:{g}".encode()).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF
    is_val = df["group"].map(bucket) < val_frac
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def balanced_sampler(df, num_samples):
    """Stop one huge dataset (e.g. Kermany, 84k scans) from drowning the small ones."""
    counts = df["source"].value_counts()
    w = np.array(df["source"].map(lambda s: 1.0 / np.sqrt(counts[s])), dtype=np.float64)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=num_samples, replacement=True)


class ClsDataset(Dataset):
    def __init__(self, df, label_cols, size, train, fundus=False, grade_col=None):
        self.df, self.label_cols, self.size, self.train = df, label_cols, size, train
        self.fundus, self.grade_col = fundus, grade_col
        self.labels = df[label_cols].fillna(-1).values.astype(np.float32)
        self.grades = (df[grade_col].fillna(-1).values.astype(np.int64)
                       if grade_col and grade_col in df.columns else None)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = A.read_rgb(self.df.at[i, "path"])
        if self.fundus:
            img, _ = A.crop_fundus_border(img)
        x, _ = A.prepare(img, self.size, self.train)
        out = {"x": torch.from_numpy(x), "y": torch.from_numpy(self.labels[i])}
        if self.grades is not None:
            out["grade"] = torch.tensor(self.grades[i])
        return out


class RouterDataset(Dataset):
    """Items are (path, class_index). 'other' images can come from folders or a torchvision dataset."""

    def __init__(self, items, size, train, extra=None):
        self.items, self.size, self.train, self.extra = items, size, train, extra

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src, y = self.items[i]
        if isinstance(src, int):  # index into torchvision dataset
            img = np.array(self.extra[src][0].convert("RGB"))
        else:
            img = A.read_rgb(src)
        x, _ = A.prepare(img, self.size, self.train, screen_p=0.8, ui_p=0.4)
        return {"x": torch.from_numpy(x), "y": torch.tensor(y)}


class SegDataset(Dataset):
    def __init__(self, df, channels, size, train, fundus=False):
        self.df, self.channels, self.size, self.train, self.fundus = df, channels, size, train, fundus
        self.avail = np.stack([df.get(f"avail_{c}", pd.Series(0, index=df.index)).fillna(0).values
                               for c in channels], 1).astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = A.read_rgb(row["image"])
        masks = []
        for c in self.channels:
            p = row.get(f"mask_{c}", "")
            p = "" if (not isinstance(p, str) or p == "nan") else p
            masks.append(A.read_mask(p, img.shape) if self.avail[i, self.channels.index(c)] else
                         np.zeros(img.shape[:2], np.float32))
        if self.fundus:
            img, masks = A.crop_fundus_border(img, masks)
        x, masks = A.prepare(img, self.size, self.train, masks=masks)
        return {"x": torch.from_numpy(x), "m": torch.from_numpy(np.stack(masks)),
                "avail": torch.from_numpy(self.avail[i])}


def list_images(folder):
    return [p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    random.seed(s + worker_id)
    np.random.seed((s + worker_id) % 2**32)
