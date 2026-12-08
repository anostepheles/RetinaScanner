"""Run the exported ONNX models on a folder of YOUR photos (e.g. phone shots of your hospital's monitors).

This mirrors what the app does, so it's how you check real-world accuracy before trusting it.
  python predict_folder.py --models exported_models --images my_monitor_photos --csv results.csv
If the photos sit in sub-folders named after the true answer (e.g. my_photos/dr/..., my_photos/normal/...),
the folder name is written next to each prediction so you can compare.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class Model:
    def __init__(self, folder, task):
        p = Path(folder) / f"{task}.onnx"
        self.ok = p.exists()
        if self.ok:
            self.sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            self.meta = json.loads((Path(folder) / f"{task}.json").read_text())

    def run(self, rgb):
        h, w = self.meta["input_size"]
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - np.float32(self.meta["mean"])) / np.float32(self.meta["std"])
        outs = self.sess.run(None, {"input": x.transpose(2, 0, 1)[None]})
        return dict(zip(self.meta["output_order"], [o[0] for o in outs]))


def summarize_cls(model, out):
    spec = model.meta["outputs"]["findings"]
    p = out["findings"]
    hits = [f"{d} {v:.0%}" for d, v, t in zip(spec["display"], p, spec["thresholds"]) if v >= t]
    s = "; ".join(hits) or "nothing above threshold"
    if "dr_grade" in out:
        g = out["dr_grade"]
        s += f" | DR grade: {model.meta['outputs']['dr_grade']['labels'][int(g.argmax())]} ({g.max():.0%})"
    return s


def summarize_seg(model, out):
    spec = model.meta["outputs"]["masks"]
    m = out["masks"]
    parts = []
    for i, (d, t) in enumerate(zip(spec["display"], spec["thresholds"])):
        b = (m[i] >= t).astype(np.uint8)
        n, _ = cv2.connectedComponents(b)
        if b.sum() > 3:
            parts.append(f"{d}: {n - 1} region(s), {b.mean():.2%} of image")
    return "; ".join(parts) or "no findings segmented"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="exported_models")
    ap.add_argument("--images", required=True)
    ap.add_argument("--csv", default="predictions.csv")
    a = ap.parse_args()
    M = {t: Model(a.models, t) for t in ("router", "fundus_cls", "fundus_seg", "oct_cls", "oct_seg")}
    rows = []
    for p in sorted(q for q in Path(a.images).rglob("*") if q.suffix.lower() in EXT):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        kind, conf = "unknown", 0.0
        if M["router"].ok:
            pr = M["router"].run(rgb)["probs"]
            kind, conf = M["router"].meta["outputs"]["probs"]["labels"][int(pr.argmax())], float(pr.max())
        row = {"file": str(p), "folder_label": p.parent.name, "type": kind, "type_conf": round(conf, 3)}
        pre = "fundus" if kind == "fundus" else "oct" if kind == "oct" else None
        if pre and M[f"{pre}_cls"].ok:
            row["diagnosis"] = summarize_cls(M[f"{pre}_cls"], M[f"{pre}_cls"].run(rgb))
        if pre and M[f"{pre}_seg"].ok:
            row["findings"] = summarize_seg(M[f"{pre}_seg"], M[f"{pre}_seg"].run(rgb))
        rows.append(row)
        print(f"{p.name}: {kind} ({conf:.0%}) | {row.get('diagnosis', '')} | {row.get('findings', '')}")
    keys = ["file", "folder_label", "type", "type_conf", "diagnosis", "findings"]
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} images -> {a.csv}")


if __name__ == "__main__":
    main()
