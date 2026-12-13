"""Turn downloaded public datasets into unified CSV manifests.

Each sub-command searches the folder you give it recursively, so it doesn't
matter exactly how the zip unpacked. Output goes to data/manifests/.

  python prepare_data.py odir    --root /data/raw/odir
  python prepare_data.py rfmid   --root /data/raw/rfmid
  python prepare_data.py aptos   --root /data/raw/aptos
  python prepare_data.py ddr     --root /data/raw/ddr        # grading + lesion masks
  python prepare_data.py idrid   --root /data/raw/idrid      # grading + lesion masks
  python prepare_data.py refuge  --images DIR --masks DIR    # optic disc / cup
  python prepare_data.py kermany --root /data/raw/kermany
  python prepare_data.py octdl   --root /data/raw/octdl
  python prepare_data.py duke    --root /data/raw/duke_dme   # OCT fluid masks (.mat)
  python prepare_data.py octseg  --images DIR --masks DIR --mapping "1:irf,2:srf,3:ped"
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from retinascan.labels import FUNDUS_LABELS, FUNDUS_SEG, OCT_LABELS, OCT_SEG  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
OUT = Path("data/manifests")
MASK_OUT = Path("data/masks")


def images_under(root):
    return [p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT and not p.name.startswith("._")]


def index_by_name(paths, prefer=None):
    idx = {}
    for p in paths:
        k = p.name.lower()
        if k not in idx or (prefer and prefer.lower() in str(p).lower()):
            idx[k] = p
    return idx


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"wrote {OUT / name}.csv  ({len(df)} rows)")
    lab = [c for c in df.columns if c in FUNDUS_LABELS + OCT_LABELS]
    if lab:
        print("  positives:", {c: int((df[c] == 1).sum()) for c in lab if (df[c] == 1).any()})


def empty_fundus_row(path, source, group):
    r = {"path": str(path), "source": source, "group": group, "dr_grade": -1}
    r.update({c: -1 for c in FUNDUS_LABELS})
    return r


def find_tables(root, must_have):
    out = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() not in {".csv", ".xlsx", ".xls"} or p.name.startswith("._"):
            continue
        try:
            df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
        except Exception:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        name = p.name.lower()
        if "sample" in name or "submission" in name or name.startswith("test"):
            continue  # Kaggle placeholder files: every label is a dummy 0
        if all(m in df.columns for m in must_have):
            out.append((p, df))
    return out


# ================================================================ fundus classification
ODIR_KEYWORDS = [
    ("normal fundus", "normal"),
    ("diabetic retinopathy", "dr"), ("nonproliferative retinopathy", "dr"), ("proliferative retinopathy", "dr"),
    ("glaucoma", "glaucoma_suspect"),
    ("cataract", "cataract_media_opacity"),
    ("age-related macular degeneration", "amd"),
    ("hypertensive retinopathy", "hypertensive_retinopathy"),
    ("myopi", "pathologic_myopia"),
    ("vein occlusion", "rvo"),
    ("artery occlusion", "rao"),
    ("epiretinal membrane", "erm"),
    ("central serous", "csr"),
    ("macular hole", "macular_hole"),
    ("optic disc edema", "disc_edema"), ("optic disk edema", "disc_edema"), ("papilledema", "disc_edema"),
    ("drusen", "drusen"),
    ("laser spot", "laser_scars"),
    ("tessellat", "tessellation"),
    ("optic disk atrophy", "optic_disc_pallor"), ("optic nerve atrophy", "optic_disc_pallor"),
    ("optic disc pallor", "optic_disc_pallor"),
]
ODIR_SKIP = ["no fundus image", "image offset", "low image quality", "anterior segment image"]


def cmd_odir(a):
    tables = find_tables(a.root, ["Left-Fundus", "Right-Fundus", "Left-Diagnostic Keywords"])
    if not tables:
        raise SystemExit("Could not find the ODIR table (needs Left-Fundus / Left-Diagnostic Keywords columns)")
    idx = index_by_name(images_under(a.root), prefer="Training Images")
    rows, seen = [], set()
    for _, df in tables:
        for _, r in df.iterrows():
            for side in ("Left", "Right"):
                fn = str(r[f"{side}-Fundus"]).strip().lower()
                if fn in seen or fn not in idx:
                    continue
                seen.add(fn)
                kw = str(r[f"{side}-Diagnostic Keywords"]).lower().replace("，", ",")
                if any(s in kw for s in ODIR_SKIP) and "," not in kw:
                    continue
                row = empty_fundus_row(idx[fn], "odir", f"odir_{r.get('ID', fn)}")
                for c in FUNDUS_LABELS:  # ODIR keyword lists are exhaustive -> absent means 0
                    row[c] = 0
                for key, lab in ODIR_KEYWORDS:
                    if key in kw:
                        row[lab] = 1
                if row["normal"] == 1 and sum(row[c] for c in FUNDUS_LABELS) > 1:
                    row["normal"] = 0
                if row["dr"] == 0:
                    row["dr_grade"] = 0
                rows.append(row)
    save(pd.DataFrame(rows), "fundus_odir")


RFMID_MAP = {
    "dr": ["DR"], "amd": ["ARMD"], "macular_hole": ["MH"], "drusen": ["DN"], "pathologic_myopia": ["MYA"],
    "rvo": ["BRVO", "CRVO"], "tessellation": ["TSLN"], "erm": ["ERM"], "laser_scars": ["LS"],
    "cataract_media_opacity": ["MS"], "csr": ["CSR"], "glaucoma_suspect": ["ODC"], "disc_edema": ["ODE"],
    "optic_disc_pallor": ["ODP"], "rao": ["CRAO", "BRAO"], "hypertensive_retinopathy": ["HR"],
}


def cmd_rfmid(a):
    tables = find_tables(a.root, ["ID", "Disease_Risk"])
    if not tables:
        raise SystemExit("Could not find RFMiD label CSVs (need ID and Disease_Risk columns)")
    imgs = images_under(a.root)
    rows = []
    for csv_path, df in tables:
        split_word = next((w for w in ("train", "valid", "test") if w in csv_path.name.lower()), "")
        cand = {}
        for p in imgs:
            if split_word and split_word not in str(p.parent).lower():
                continue
            cand.setdefault(p.stem, p)
        for _, r in df.iterrows():
            key = str(int(r["ID"])) if str(r["ID"]).replace(".0", "").isdigit() else str(r["ID"])
            if key not in cand:
                continue
            row = empty_fundus_row(cand[key], "rfmid", f"rfmid_{split_word}_{key}")
            for lab, cols in RFMID_MAP.items():
                present = [c for c in cols if c in df.columns]
                if present:
                    row[lab] = int(any(int(r[c]) == 1 for c in present))
            row["normal"] = int(int(r["Disease_Risk"]) == 0)
            if row["normal"]:
                row.update({c: 0 for c in FUNDUS_LABELS if c != "normal"})
                row["dr_grade"] = 0
            rows.append(row)
    save(pd.DataFrame(rows), "fundus_rfmid")


def _grade_rows(pairs, source):
    rows = []
    for path, g in pairs:
        g = int(g)
        if g < 0 or g > 4:
            continue  # e.g. DDR grade 5 = ungradable
        row = empty_fundus_row(path, source, f"{source}_{Path(path).stem}")
        row["dr_grade"] = g
        row["dr"] = int(g > 0)
        if g > 0:
            row["normal"] = 0
        rows.append(row)
    return rows


def cmd_aptos(a):
    tables = find_tables(a.root, ["id_code", "diagnosis"])
    idx = {p.stem: p for p in images_under(a.root)}
    pairs = [(idx[r.id_code], r.diagnosis) for _, df in tables for r in df.itertuples() if r.id_code in idx]
    save(pd.DataFrame(_grade_rows(pairs, "aptos")), "fundus_aptos")


def _lesion_masks(root, names, mask_dirs):
    """Index mask files that live in folders named after the lesion (DDR layout)."""
    idx = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in IMG_EXT and p.parent.name.upper() in mask_dirs:
            idx[(mask_dirs[p.parent.name.upper()], p.stem)] = p
    return idx


NAME_COLS = ["id_code", "image", "Image", "image_id", "filename", "file", "name", "Image name", "id"]
GRADE_COLS = ["diagnosis", "level", "grade", "Grade", "dr_grade", "label", "Retinopathy grade", "DR_grade"]


def _grade_tables(root):
    """Any CSV/XLSX that pairs an image name with a 0-4 DR grade."""
    out = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() not in {".csv", ".xlsx", ".xls"} or p.name.startswith("._"):
            continue
        low = p.name.lower()
        if "sample" in low or "submission" in low:
            continue
        try:
            df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
        except Exception:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        nc = next((c for c in NAME_COLS if c in df.columns), None)
        gc = next((c for c in GRADE_COLS if c in df.columns), None)
        if nc and gc:
            out.append((p, df[[nc, gc]].rename(columns={nc: "name", gc: "grade"})))
    return out


def print_tree(root, depth=3):
    """Shown when a dataset's layout isn't recognised, so it can be diagnosed."""
    root = Path(root)
    print(f"  layout of {root} (folders, file counts, sample files):")
    for d in sorted([root] + [p for p in root.rglob("*") if p.is_dir()]):
        rel = d.relative_to(root)
        if len(rel.parts) > depth:
            continue
        files = [f for f in d.iterdir() if f.is_file()]
        sample = ", ".join(f.name for f in files[:3])
        print(f"    {'  ' * len(rel.parts)}{rel.name or '.'}/  [{len(files)} files] {sample}")


LESION_DIRS = {"MA": "microaneurysm", "HE": "hemorrhage", "EX": "hard_exudate", "SE": "soft_exudate",
               "MICROANEURYSMS": "microaneurysm", "HAEMORRHAGES": "hemorrhage", "HEMORRHAGES": "hemorrhage",
               "HARD EXUDATES": "hard_exudate", "HARD_EXUDATES": "hard_exudate",
               "SOFT EXUDATES": "soft_exudate", "SOFT_EXUDATES": "soft_exudate"}


def cmd_ddr(a):
    root = Path(a.root)
    imgs = images_under(root)
    masks = {}
    for p in imgs:
        key = p.parent.name.upper()
        if key in LESION_DIRS:
            masks[(LESION_DIRS[key], p.stem)] = p
    mask_stems = {s for _, s in masks}
    plain = [p for p in imgs if p.parent.name.upper() not in LESION_DIRS]
    by_name, by_stem = {}, {}
    for p in plain:
        by_name.setdefault(p.name, p)
        by_stem.setdefault(p.stem, p)

    # ---- DR grading: txt files ("name grade") and/or CSV tables
    pairs, seen = [], set()
    for txt in root.rglob("*.txt"):
        for line in txt.read_text(errors="ignore").splitlines():
            parts = line.strip().replace(",", " ").split()
            if len(parts) == 2 and parts[1].isdigit():
                p = by_name.get(parts[0]) or by_stem.get(Path(parts[0]).stem)
                if p is not None and p not in seen:
                    seen.add(p)
                    pairs.append((p, parts[1]))
    for _, df in _grade_tables(root):
        for name, g in zip(df["name"].astype(str), df["grade"]):
            p = by_name.get(name) or by_stem.get(Path(name).stem)
            if p is not None and p not in seen and str(g).strip().lstrip("-").isdigit():
                seen.add(p)
                pairs.append((p, int(g)))
    if pairs:
        save(pd.DataFrame(_grade_rows(pairs, "ddr")), "fundus_ddr")

    # ---- lesion segmentation
    rows = []
    for p in plain:
        if p.stem not in mask_stems:
            continue
        row = {"image": str(p), "source": "ddr", "group": f"ddr_{p.stem}"}
        for c in FUNDUS_SEG:
            avail = c in ("microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate")
            row[f"avail_{c}"] = int(avail)
            row[f"mask_{c}"] = str(masks.get((c, p.stem), "")) if avail else ""
        rows.append(row)
    if rows:
        save(pd.DataFrame(rows), "fundusseg_ddr")
    if not pairs and not rows:
        print("DDR: no grades or lesion masks recognised.")
        print_tree(root)


def cmd_idrid(a):
    root = Path(a.root)
    imgs = images_under(root)
    # grading part
    pairs = []
    by_stem = {p.stem: p for p in imgs if "grading" in str(p).lower()}
    for _, df in find_tables(root, ["Image name", "Retinopathy grade"]):
        for _, r in df.iterrows():
            s = str(r["Image name"]).strip()
            if s in by_stem:
                pairs.append((by_stem[s], r["Retinopathy grade"]))
    if pairs:
        save(pd.DataFrame(_grade_rows(pairs, "idrid")), "fundus_idrid")
    # segmentation part: masks named IDRiD_01_MA.tif etc.
    suffix = {"MA": "microaneurysm", "HE": "hemorrhage", "EX": "hard_exudate", "SE": "soft_exudate", "OD": "optic_disc"}
    masks = {}
    for p in imgs:
        m = re.match(r"(IDRiD_\d+)_(MA|HE|EX|SE|OD)$", p.stem)
        if m:
            masks[(suffix[m.group(2)], m.group(1))] = p
    rows = []
    for p in imgs:
        if not re.match(r"IDRiD_\d+$", p.stem) or "segmentation" not in str(p).lower():
            continue
        if not any((c, p.stem) in masks for c in suffix.values()):
            continue
        row = {"image": str(p), "source": "idrid", "group": f"idrid_{p.stem}"}
        for c in FUNDUS_SEG:
            avail = c != "optic_cup"
            row[f"avail_{c}"] = int(avail)
            row[f"mask_{c}"] = str(masks.get((c, p.stem), "")) if avail else ""  # missing SE file = none present
        rows.append(row)
    if rows:
        save(pd.DataFrame(rows), "fundusseg_idrid")


def cmd_refuge(a):
    """REFUGE-style masks: 0 = cup, 128 = rim, 255 = background."""
    masks = {p.stem: p for p in images_under(a.masks)}
    out_dir = MASK_OUT / "refuge"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in images_under(a.images):
        mp = masks.get(p.stem)
        if mp is None:
            continue
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        disc, cup = out_dir / f"{p.stem}_disc.png", out_dir / f"{p.stem}_cup.png"
        cv2.imwrite(str(disc), ((m < 200) * 255).astype(np.uint8))
        cv2.imwrite(str(cup), ((m < 64) * 255).astype(np.uint8))
        row = {"image": str(p), "source": "refuge", "group": f"refuge_{p.stem}"}
        for c in FUNDUS_SEG:
            row[f"avail_{c}"] = int(c in ("optic_disc", "optic_cup"))
            row[f"mask_{c}"] = str(disc) if c == "optic_disc" else str(cup) if c == "optic_cup" else ""
        rows.append(row)
    save(pd.DataFrame(rows), "fundusseg_refuge")


# ================================================================ OCT classification
def _oct_row(path, source, group, positives, normal):
    row = {"path": str(path), "source": source, "group": group}
    row.update({c: -1 for c in OCT_LABELS})
    row["normal"] = int(normal)
    if normal:
        row.update({c: 0 for c in OCT_LABELS if c != "normal"})
    for c in positives:
        row[c] = 1
    return row


def cmd_kermany(a):
    mapping = {"CNV": ["cnv", "amd"], "DME": ["dme"], "DRUSEN": ["drusen", "amd"], "NORMAL": []}
    rows = []
    for p in images_under(a.root):
        s = str(p).lower()
        if "chest" in s or "xray" in s or "x-ray" in s:  # the Kermany zip also holds chest X-rays
            continue
        cls = p.parent.name.upper()
        if cls not in mapping:
            continue
        parts = p.stem.split("-")
        group = f"kermany_{parts[1]}" if len(parts) >= 3 else f"kermany_{p.stem}"
        rows.append(_oct_row(p, "kermany", group, mapping[cls], cls == "NORMAL"))
    save(pd.DataFrame(rows), "oct_kermany")


def cmd_octdl(a):
    mapping = {"AMD": ["amd"], "DME": ["dme"], "ERM": ["erm"], "RAO": ["rao"], "RVO": ["rvo"], "VID": ["vmi"], "NO": []}
    rows = []
    for p in images_under(a.root):
        cls = p.parent.name.upper()
        if cls not in mapping:
            continue
        parts = p.stem.split("_")
        group = f"octdl_{parts[1]}" if len(parts) >= 3 else f"octdl_{p.stem}"
        rows.append(_oct_row(p, "octdl", group, mapping[cls], cls == "NO"))
    save(pd.DataFrame(rows), "oct_octdl")


# ================================================================ OCT segmentation
def cmd_duke(a):
    """Duke 2015 DME dataset: Subject_XX.mat with 'images' and 'manualFluid1' (NaN = not annotated)."""
    from scipy.io import loadmat
    out_dir = MASK_OUT / "duke"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mat in sorted(Path(a.root).rglob("*.mat")):
        d = loadmat(str(mat))
        if "images" not in d:
            continue
        vol = d["images"]
        fluid = d.get("manualFluid1")
        if fluid is None:
            continue
        for k in range(vol.shape[2]):
            f = fluid[:, :, k].astype(np.float32)
            if np.all(np.isnan(f)):
                continue
            img = vol[:, :, k]
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            ip, mp = out_dir / f"{mat.stem}_{k:02d}.png", out_dir / f"{mat.stem}_{k:02d}_fluid.png"
            cv2.imwrite(str(ip), img)
            cv2.imwrite(str(mp), ((np.nan_to_num(f) > 0) * 255).astype(np.uint8))
            row = {"image": str(ip), "source": "duke", "group": f"duke_{mat.stem}"}
            for c in OCT_SEG:
                row[f"avail_{c}"] = int(c == "fluid_any")
                row[f"mask_{c}"] = str(mp) if c == "fluid_any" else ""
            rows.append(row)
    save(pd.DataFrame(rows), "octseg_duke")


def cmd_octseg(a):
    """Any OCT set with index masks, e.g. RETOUCH/AROI after export to PNG. --mapping '1:irf,2:srf,3:ped'."""
    mapping = {}
    for kv in a.mapping.split(","):
        v, c = kv.split(":")
        assert c in OCT_SEG, f"{c} not in {OCT_SEG}"
        mapping.setdefault(c, []).append(int(v))
    masks = {p.stem: p for p in images_under(a.masks)}
    out_dir = MASK_OUT / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in images_under(a.images):
        mp = masks.get(p.stem)
        if mp is None:
            continue
        m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if m.ndim == 3:
            m = m[..., 0]
        row = {"image": str(p), "source": a.name, "group": f"{a.name}_{p.stem.rsplit('_', 1)[0]}"}
        any_fluid = np.zeros(m.shape, bool)
        for c in OCT_SEG:
            if c in mapping:
                b = np.isin(m, mapping[c])
                if c != "fluid_any":
                    any_fluid |= b
                out = out_dir / f"{p.stem}_{c}.png"
                cv2.imwrite(str(out), (b * 255).astype(np.uint8))
                row[f"avail_{c}"], row[f"mask_{c}"] = 1, str(out)
            else:
                row[f"avail_{c}"], row[f"mask_{c}"] = 0, ""
        if "fluid_any" not in mapping and any(c in mapping for c in ("irf", "srf", "ped")):
            out = out_dir / f"{p.stem}_fluid_any.png"
            cv2.imwrite(str(out), (any_fluid * 255).astype(np.uint8))
            row["avail_fluid_any"], row["mask_fluid_any"] = 1, str(out)
        rows.append(row)
    save(pd.DataFrame(rows), f"octseg_{a.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("odir", "rfmid", "aptos", "ddr", "idrid", "kermany", "octdl", "duke"):
        s = sub.add_parser(name)
        s.add_argument("--root", required=True)
    s = sub.add_parser("refuge")
    s.add_argument("--images", required=True)
    s.add_argument("--masks", required=True)
    s = sub.add_parser("octseg")
    s.add_argument("--images", required=True)
    s.add_argument("--masks", required=True)
    s.add_argument("--mapping", required=True)
    s.add_argument("--name", default="custom")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    global OUT, MASK_OUT
    OUT, MASK_OUT = Path(a.out) / "manifests", Path(a.out) / "masks"
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
