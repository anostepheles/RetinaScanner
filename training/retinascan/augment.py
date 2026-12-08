"""Image loading and augmentation, including simulation of 'phone photo of a monitor'.

Public datasets are clean digital files, but the app sees phone photos of a
screen: moire, subpixel grid, glare, colour cast, lifted blacks, tilt and
surrounding UI. We fake all of that during training so the model learns to
ignore it. Pure numpy/OpenCV so there are no version-fragile dependencies.
"""
import random

import cv2
import numpy as np

from .labels import IMAGENET_MEAN, IMAGENET_STD


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path, shape):
    """Binary mask (float32 0/1). Empty path -> all zeros."""
    if not path:
        return np.zeros(shape[:2], np.float32)
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m.max(axis=2)
    if m.shape[:2] != shape[:2]:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (m > 0).astype(np.float32)


def crop_fundus_border(img, masks=None, thresh=12):
    """Trim the black surround of a fundus photo so all datasets start framed alike."""
    small = cv2.resize(img, (256, int(256 * img.shape[0] / img.shape[1])))
    fg = small.max(axis=2) > thresh
    ys, xs = np.where(fg)
    if len(xs) < 100:
        return img, masks
    sx = img.shape[1] / small.shape[1]
    sy = img.shape[0] / small.shape[0]
    x0, x1 = int(xs.min() * sx), int((xs.max() + 1) * sx)
    y0, y1 = int(ys.min() * sy), int((ys.max() + 1) * sy)
    img = img[y0:y1, x0:x1]
    if masks is not None:
        masks = [m[y0:y1, x0:x1] for m in masks]
    return img, masks


# ---------------------------------------------------------------- geometry
def _surround_with_ui(img, masks):
    """Place the image inside a fake viewer window (dark bezel + UI blocks)."""
    h, w = img.shape[:2]
    pad = [int(random.uniform(0.03, 0.25) * s) for s in (h, h, w, w)]
    bg = random.randint(0, 70)
    out = np.full((h + pad[0] + pad[1], w + pad[2] + pad[3], 3), bg, np.uint8)
    out[pad[0]:pad[0] + h, pad[2]:pad[2] + w] = img
    for _ in range(random.randint(0, 6)):  # buttons / text bars of the device software
        x0 = random.randint(0, out.shape[1] - 10)
        y0 = random.randint(0, out.shape[0] - 6)
        bw, bh = random.randint(10, max(11, out.shape[1] // 4)), random.randint(4, max(5, out.shape[0] // 25))
        inside = (pad[0] - bh < y0 < pad[0] + h) and (pad[2] - bw < x0 < pad[2] + w)
        if inside:
            continue
        cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), [random.randint(90, 255)] * 3, -1)
    if masks is not None:
        masks = [cv2.copyMakeBorder(m, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_CONSTANT, value=0) for m in masks]
    return out, masks


def geometric(img, masks, size, train):
    """Resize to size x size (plain stretch, same as the app) with random perspective when training."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    if train:
        if random.random() < 0.5:
            dst = dst[[1, 0, 3, 2]]  # horizontal flip
        c = np.float32([size / 2, size / 2])
        ang = np.deg2rad(random.uniform(-15, 15))
        sc = random.uniform(0.85, 1.12)
        R = np.float32([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * sc
        dst = (dst - c) @ R.T + c
        dst += np.float32([random.uniform(-0.05, 0.05) * size, random.uniform(-0.05, 0.05) * size])
        dst += np.random.uniform(-0.06, 0.06, dst.shape).astype(np.float32) * size  # keystone / tilt
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    border = random.randint(0, 40) if train else 0
    out = cv2.warpPerspective(img, M, (size, size), flags=cv2.INTER_AREA if not train else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(border, border, border))
    if masks is not None:
        masks = [(cv2.warpPerspective(m, M, (size, size), flags=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
                 for m in masks]
    return out, masks


# ---------------------------------------------------------------- photometric
def screen_artifacts(img):
    """Moire, subpixel grid, glare, colour cast, lifted blacks — what a phone camera adds to a monitor."""
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if random.random() < 0.6:  # moire: interference of two sinusoids
        a = np.deg2rad(random.uniform(0, 180))
        freq = random.uniform(0.15, 0.9)
        wave = np.sin((xx * np.cos(a) + yy * np.sin(a)) * freq)
        wave *= np.sin((xx * np.cos(a + 0.05) + yy * np.sin(a + 0.05)) * freq * random.uniform(0.9, 1.1))
        f += wave[..., None] * random.uniform(3, 14)
    if random.random() < 0.4:  # RGB subpixel stripes
        period = random.choice([2, 3, 4])
        phase = (xx.astype(int) // max(1, random.randint(1, 2))) % period
        for ch in range(3):
            f[..., ch] *= np.where(phase == ch % period, 1.0, random.uniform(0.85, 0.97))
    if random.random() < 0.5:  # glare blob
        cx, cy = random.uniform(0, w), random.uniform(0, h)
        r = random.uniform(0.1, 0.5) * max(h, w)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
        f += blob[..., None] * random.uniform(20, 90)
    if random.random() < 0.6:  # monitor colour temperature / camera white balance
        f *= np.random.uniform(0.85, 1.15, 3).astype(np.float32)
    if random.random() < 0.5:  # lifted blacks + reduced contrast
        black = random.uniform(5, 35)
        f = black + f * (1 - black / 255.0) * random.uniform(0.8, 1.0)
    if random.random() < 0.4:  # vignetting
        d = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        f *= (1 - d * random.uniform(0.1, 0.4))[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


def photometric(img):
    f = img.astype(np.float32)
    f = f * random.uniform(0.75, 1.25) + random.uniform(-25, 25)  # contrast / brightness
    if random.random() < 0.5:
        g = random.uniform(0.7, 1.4)
        f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** g
    if random.random() < 0.3:  # saturation
        gray = f.mean(axis=2, keepdims=True)
        f = gray + (f - gray) * random.uniform(0.6, 1.4)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.3:  # sensor noise
        img = np.clip(img.astype(np.int16) + np.random.normal(0, random.uniform(2, 8), img.shape), 0, 255).astype(np.uint8)
    if random.random() < 0.4:  # JPEG
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(35, 90)])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return img


def to_tensor_array(img):
    f = img.astype(np.float32) / 255.0
    f = (f - np.float32(IMAGENET_MEAN)) / np.float32(IMAGENET_STD)
    return np.ascontiguousarray(f.transpose(2, 0, 1))


def prepare(img, size, train, masks=None, screen_p=0.6, ui_p=0.25):
    """Full pipeline -> (CHW float array, list of HxW masks or None)."""
    if train and random.random() < ui_p:
        img, masks = _surround_with_ui(img, masks)
    img, masks = geometric(img, masks, size, train)
    if train:
        if random.random() < screen_p:
            img = screen_artifacts(img)
        img = photometric(img)
    return to_tensor_array(img), masks
