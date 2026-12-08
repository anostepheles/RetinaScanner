"""Create tiny fake copies of each public dataset's folder layout for a smoke test.

  python tests/make_fake_datasets.py /tmp/fake_raw
Then run tests/smoke_test.sh. Images are random blobs; this only checks the plumbing.
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def fundus(path, size=(300, 260)):
    img = np.zeros((size[1], size[0], 3), np.uint8)
    cv2.circle(img, (size[0] // 2, size[1] // 2), min(size) // 2 - 5, (40, 70, 160), -1)
    cv2.circle(img, (size[0] // 2 + 40, size[1] // 2), 18, (150, 200, 230), -1)
    for _ in range(5):
        cv2.circle(img, (random.randint(60, 240), random.randint(60, 200)), 3, (20, 20, 120), -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def oct_img(path):
    img = (np.random.rand(200, 300) * 60).astype(np.uint8)
    cv2.rectangle(img, (0, 90), (300, 110), 200, -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def mask(path, shape, n=3, ext_val=255):
    m = np.zeros(shape, np.uint8)
    for _ in range(n):
        cv2.circle(m, (random.randint(20, shape[1] - 20), random.randint(20, shape[0] - 20)), 6, ext_val, -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), m)


def main(root):
    r = Path(root)
    random.seed(0)
    # ODIR
    rows = []
    kws = ["normal fundus", "moderate non proliferative retinopathy，diabetic retinopathy", "glaucoma",
           "cataract", "dry age-related macular degeneration", "pathological myopia", "lens dust，normal fundus"]
    for i in range(30):
        for s in ("left", "right"):
            fundus(r / f"odir/ODIR-5K/Training Images/{i}_{s}.jpg")
        rows.append({"ID": i, "Left-Fundus": f"{i}_left.jpg", "Right-Fundus": f"{i}_right.jpg",
                     "Left-Diagnostic Keywords": random.choice(kws), "Right-Diagnostic Keywords": random.choice(kws)})
    pd.DataFrame(rows).to_csv(r / "odir/full_df.csv", index=False)
    # RFMiD
    cols = ["ID", "Disease_Risk", "DR", "ARMD", "MH", "DN", "MYA", "BRVO", "TSLN", "ERM", "LS", "MS", "CSR", "ODC",
            "CRVO", "ODP", "ODE", "HR", "CRAO", "BRAO"]
    for split, folder in (("Training", "Training_Set/Training"), ("Validation", "Evaluation_Set/Validation")):
        rr = []
        for i in range(1, 16):
            fundus(r / f"rfmid/{folder}/{i}.png")
            v = {c: int(random.random() < 0.15) for c in cols[2:]}
            v.update(ID=i, Disease_Risk=int(any(v.values())))
            rr.append(v)
        pd.DataFrame(rr)[cols].to_csv(r / f"rfmid/{folder.split('/')[0]}/RFMiD_{split}_Labels.csv", index=False)
    # APTOS
    rr = []
    for i in range(30):
        fundus(r / f"aptos/train_images/a{i:03d}.png")
        rr.append({"id_code": f"a{i:03d}", "diagnosis": random.randint(0, 4)})
    pd.DataFrame(rr).to_csv(r / "aptos/train.csv", index=False)
    # DDR grading + lesion seg
    lines = []
    for i in range(20):
        n = f"007-{i:04d}-000.jpg"
        fundus(r / f"ddr/DR_grading/train/{n}")
        lines.append(f"{n} {random.randint(0, 5)}")
    (r / "ddr/DR_grading/train.txt").write_text("\n".join(lines))
    for i in range(12):
        n = f"seg{i:03d}"
        fundus(r / f"ddr/lesion_segmentation/train/image/{n}.jpg")
        for les in ("EX", "HE", "MA", "SE"):
            mask(r / f"ddr/lesion_segmentation/train/label/{les}/{n}.tif", (260, 300), n=random.randint(0, 3))
    # IDRiD seg + grading
    for i in range(1, 11):
        n = f"IDRiD_{i:02d}"
        fundus(r / f"idrid/A. Segmentation/1. Original Images/a. Training Set/{n}.jpg")
        for k, d in (("MA", "1. Microaneurysms"), ("HE", "2. Haemorrhages"), ("EX", "3. Hard Exudates"),
                     ("OD", "5. Optic Disc")):
            mask(r / f"idrid/A. Segmentation/2. All Segmentation Groundtruths/a. Training Set/{d}/{n}_{k}.tif",
                 (260, 300))
    rr = []
    for i in range(1, 16):
        n = f"IDRiD_{i:03d}"
        fundus(r / f"idrid/B. Disease Grading/1. Original Images/a. Training Set/{n}.jpg")
        rr.append({"Image name": n, "Retinopathy grade": random.randint(0, 4), "Risk of macular edema ": 0})
    (r / "idrid/B. Disease Grading/2. Groundtruths").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rr).to_csv(r / "idrid/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
                            index=False)
    # REFUGE
    for i in range(10):
        fundus(r / f"refuge/images/g{i:04d}.jpg")
        m = np.full((260, 300), 255, np.uint8)
        cv2.circle(m, (190, 130), 30, 128, -1)
        cv2.circle(m, (190, 130), 14, 0, -1)
        (r / "refuge/masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(r / f"refuge/masks/g{i:04d}.bmp"), m)
    # Kermany (+ chest x-ray decoy that must be ignored)
    for cls in ("CNV", "DME", "DRUSEN", "NORMAL"):
        for i in range(12):
            oct_img(r / f"kermany/OCT2017/train/{cls}/{cls}-{1000 + i % 4}-{i}.jpeg")
    oct_img(r / "kermany/chest_xray/train/NORMAL/IM-0001.jpeg")
    # OCTDL
    for cls in ("AMD", "DME", "ERM", "NO", "RAO", "RVO", "VID"):
        for i in range(6):
            oct_img(r / f"octdl/OCTDL/{cls}/{cls.lower()}_{2000 + i % 3}_{i}.jpg")
    # Duke DME .mat
    from scipy.io import savemat
    (r / "duke").mkdir(parents=True, exist_ok=True)
    for s in range(1, 3):
        vol = (np.random.rand(120, 160, 6) * 255).astype(np.float64)
        fl = np.full((120, 160, 6), np.nan)
        for k in (1, 3, 5):
            fl[:, :, k] = 0
            fl[50:60, 40 + 10 * k:60 + 10 * k, k] = 1
        savemat(str(r / f"duke/Subject_{s:02d}.mat"), {"images": vol, "manualFluid1": fl})
    # generic OCT index-mask set (e.g. RETOUCH exported to PNG)
    for i in range(8):
        oct_img(r / f"retouch/images/vol{i // 4}_{i}.png")
        m = np.zeros((200, 300), np.uint8)
        m[100:110, 50:80] = 1
        m[120:130, 150:170] = 2
        m[140:145, 200:230] = 3
        (r / "retouch/masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(r / f"retouch/masks/vol{i // 4}_{i}.png"), m)
    # 'other' photos for the router
    for i in range(20):
        img = (np.random.rand(200, 260, 3) * 255).astype(np.uint8)
        (r / "other").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(r / f"other/o{i}.jpg"), img)
    print("fake datasets in", r)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake_raw")
