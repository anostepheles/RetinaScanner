"""Downscale big dataset images in place (e.g. 4288px IDRiD -> 1280px) so Colab's 2 CPUs can keep up.

Lesion masks are shrunk with 'any pixel set' logic so tiny microaneurysms survive.
  python shrink_images.py /content/raw --max-side 1280
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
MAX = 1280


def shrink(p):
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        return 0
    h, w = img.shape[:2]
    if max(h, w) <= MAX:
        return 0
    s = MAX / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    sample = img[::8, ::8]
    vals = np.unique(sample)
    if img.dtype == np.uint8 and len(vals) <= 2:  # binary mask
        out = (cv2.resize((img > 0).astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
    elif img.dtype == np.uint8 and len(vals) <= 8:  # index / REFUGE mask
        out = cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)
    else:
        out = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    if p.suffix.lower() in (".jpg", ".jpeg"):
        cv2.imwrite(str(p), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(str(p), out)
    return 1


def main():
    global MAX
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--max-side", type=int, default=1280)
    a = ap.parse_args()
    MAX = a.max_side
    files = [p for p in Path(a.root).rglob("*") if p.suffix.lower() in EXT]
    with Pool(initializer=_init, initargs=(MAX,)) as pool:
        n = sum(pool.imap_unordered(shrink, files, chunksize=64))
    print(f"shrunk {n} of {len(files)} images")


def _init(m):
    global MAX
    MAX = m


if __name__ == "__main__":
    main()
