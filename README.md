# RetinaScan

An Android app that photographs a **fundus photo or OCT B-scan shown on a monitor** and:

1. **Identifies the scan**: fundus photo, OCT B-scan, or not a retinal image
2. **Suggests diagnoses**:
   - Fundus: DR (with grade), glaucoma suspect, AMD, RVO/RAO, myopia, ERM, CSR, macular hole, disc edema and more
   - OCT: CNV, DME, drusen, ERM, RVO, RAO, VMT/hole
3. **Marks findings on the image**:
   - Fundus: microaneurysms, hemorrhages, hard exudates, cotton-wool spots, optic disc and cup with cup-to-disc ratio
   - OCT: retinal fluid, split into IRF / SRF / PED when trained on typed data

> **For education and research only.** This is not a registered medical device. If it is ever used for clinical
> decisions, it becomes software as a medical device and needs Philippine FDA registration plus a proper
> validation study.

```
phone photo ──► crop ──► router ──► fundus? ──► fundus_cls (diagnoses + DR grade) + fundus_seg (lesions, disc/cup)
                                 └► OCT?    ──► oct_cls   (diagnoses)             + oct_seg   (fluid)
```
All five models run **on the phone** (ONNX Runtime). Images never leave the device.

---

## How to build it (no coding needed)

### 1. Put this project on GitHub
Create a new repository called `RetinaScan` and upload everything in this folder, keeping the folders as they are.

### 2. Train the models in Google Colab (free GPU)
1. Open `training/RetinaScan_Training.ipynb` in Google Colab (on GitHub, open the file and use **Open in Colab**,
   or upload it at colab.research.google.com).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. In the first cell, change `REPO_URL` to your repository's address.
4. Run the cells in order. The notebook downloads the public datasets, trains each model and saves everything to
   your Google Drive. It takes about 4–5 hours of GPU time in total, and you can spread it over several sessions.
5. The last step downloads **`models.zip`**.

### 3. Build the APK
1. On GitHub, open your repo, then **Releases → Draft a new release**. Use tag `models-v1`, attach `models.zip`,
   then **Publish**.
2. Publishing starts the **Build APK** workflow automatically. You can also run it from **Actions → Build APK → Run workflow**.
3. When it turns green, open the run and download **RetinaScan-apk** under *Artifacts*. Unzip it and install the
   `.apk` on your phone.

When you retrain, publish a new release with the new `models.zip` and the next build picks it up.

---

## Training data (public, labelled datasets)

| Dataset | Type | Used for | Get it |
|---|---|---|---|
| Kermany OCT2017 | OCT, 84k | CNV / DME / drusen / normal | Kaggle (automatic) |
| OCTDL | OCT, 2k | AMD, DME, ERM, RVO, RAO, VMI | Mendeley Data (manual) |
| ODIR-5K | Fundus, ~7k eyes | multi-disease | Kaggle (automatic) |
| RFMiD | Fundus, 3.2k | 46 conditions | Kaggle (automatic) |
| APTOS 2019 | Fundus, 3.6k | DR grade | Kaggle competition (automatic, accept rules first) |
| DDR | Fundus, 13k + 757 masks | DR grade + lesion masks | Kaggle (automatic) |
| IDRiD | Fundus, 516 + 81 masks | DR grade + lesion + disc masks | IEEE DataPort (manual) |
| REFUGE | Fundus | optic disc + cup masks | grand-challenge (manual) |
| Duke 2015 DME | OCT | fluid masks | Duke website (manual) |
| RETOUCH | OCT | IRF / SRF / PED masks | grand-challenge, on request |

Each dataset covers only some conditions, so training uses **masked labels**. A condition a dataset doesn't
annotate is ignored rather than counted as "absent". **Check each dataset's license.** Several allow research or
non-commercial use only.

## Why photos of a monitor are hard, and what this does about it
Public datasets are clean digital files. The app sees phone photos of screens. During training, every image gets
random **moiré, subpixel grid, glare, colour cast, lifted blacks, tilt/keystone, blur, JPEG compression and fake
viewer-software borders** (`training/retinascan/augment.py`). In the app you crop to the scan before analysis.

Still, the only real test is **your own photos** of your hospital's devices. Put de-identified phone photos in
sub-folders named after the true answer and run notebook step 7 (`predict_folder.py`). Expect lower accuracy than
the validation numbers printed during training. If it's weak on your devices, add ~100–300 of your own labelled
photos as an extra manifest and retrain (with ethics-board approval).

## Project layout
```
training/
  RetinaScan_Training.ipynb   Colab notebook — runs everything below
  prepare_data.py             datasets → unified CSV manifests
  shrink_images.py            downsizes huge images so Colab keeps up
  train_cls.py                router / fundus_cls / oct_cls
  train_seg.py                fundus_seg / oct_seg
  export_onnx.py              → .onnx + .json (labels, thresholds, colours) + models.zip
  predict_folder.py           test exported models on your own photos
  retinascan/                 labels, augmentation, datasets, models
  tests/                      fake datasets + smoke test of the whole pipeline
android/                      Kotlin + Jetpack Compose + CameraX + ONNX Runtime
.github/workflows/build-apk.yml
```

## Known limitations
- Lesion masks are predicted at 512×512. The smallest microaneurysms in a wide-field photo can be missed.
- The cup-to-disc ratio comes from segmented masks and is only an estimate. It is not a glaucoma diagnosis.
- OCT fluid typing (IRF/SRF/PED) needs RETOUCH or a similar dataset. Duke alone gives untyped "fluid".
- Each OCT image is a single B-scan. Volumes, thickness maps and OCT-A are not supported.
- Rare conditions have few training examples, so their probabilities are less reliable.
