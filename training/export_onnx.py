"""Export trained checkpoints to ONNX + a JSON sidecar the Android app reads.

  python export_onnx.py --ckpt-dir checkpoints --out exported_models
Produces router.onnx/.json, fundus_cls.*, fundus_seg.*, oct_cls.*, oct_seg.* (whichever exist)
and models.zip ready to attach to a GitHub Release.
"""
import argparse
import datetime
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from retinascan.labels import DR_GRADES, IMAGENET_MEAN, IMAGENET_STD, TASKS  # noqa: E402
from retinascan.models import ClsNet, ExportCls, ExportSeg, make_seg  # noqa: E402


def export(ckpt_path, out_dir):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    task = ck["task"]
    size = ck["size"]
    info = TASKS[task]
    meta = {"task": task, "input_size": [size, size], "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
            "exported": datetime.date.today().isoformat(), "epoch": ck.get("epoch"), "metrics": ck.get("metrics", {})}
    if task.endswith("_seg"):
        net = make_seg(ck["encoder"], len(info["labels"]), pretrained=False)
        net.load_state_dict(ck["state_dict"])
        model = ExportSeg(net).eval()
        out_names = ["masks"]
        meta["outputs"] = {"masks": {"type": "sigmoid_masks", "labels": info["labels"], "display": info["display"],
                                     "colors": info["colors"], "thresholds": ck["thresholds"]}}
    else:
        router = task == "router"
        net = ClsNet(ck["backbone"], len(info["labels"]), ck.get("n_grades", 0), pretrained=False,
                     multilabel=not router)
        net.load_state_dict(ck["state_dict"])
        model = ExportCls(net).eval()
        out_names = ["probs"] if router else ["findings"]
        meta["outputs"] = {out_names[0]: {"type": "softmax" if router else "sigmoid", "labels": info["labels"],
                                          "display": info["display"], "thresholds": ck["thresholds"]}}
        if ck.get("n_grades"):
            out_names.append("dr_grade")
            meta["outputs"]["dr_grade"] = {"type": "softmax", "labels": DR_GRADES, "display": DR_GRADES}
    meta["output_order"] = out_names

    x = torch.randn(1, 3, size, size)
    onnx_path = out_dir / f"{task}.onnx"
    torch.onnx.export(model, x, str(onnx_path), input_names=["input"], output_names=out_names,
                      opset_version=17, do_constant_folding=True, dynamo=False)
    # Pull any external weight file back into a single .onnx (the app loads one file).
    import onnx
    m = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(m, str(onnx_path), save_as_external_data=False)
    for extra in out_dir.glob(f"{task}.onnx.data"):
        extra.unlink()

    # sanity check: ONNX Runtime output == PyTorch output
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": x.numpy()})
    with torch.no_grad():
        pt_out = model(x)
    pt_out = pt_out if isinstance(pt_out, tuple) else (pt_out,)
    err = max(float(np.abs(o - p.numpy()).max()) for o, p in zip(ort_out, pt_out))
    meta["export_max_abs_diff"] = err
    (out_dir / f"{task}.json").write_text(json.dumps(meta, indent=2))
    mb = onnx_path.stat().st_size / 1e6
    print(f"{task}: {onnx_path} ({mb:.1f} MB), max |onnx - torch| = {err:.2e}")
    if err > 1e-3:
        print("  WARNING: large export difference")
    return onnx_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--out", default="exported_models")
    ap.add_argument("--which", default="best", choices=["best", "last"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for task in TASKS:
        ck = Path(a.ckpt_dir) / f"{task}_{a.which}.pt"
        if ck.exists():
            export(ck, out)
            done.append(task)
        else:
            print(f"{task}: no checkpoint ({ck}) - skipped")
    with zipfile.ZipFile(out / "models.zip", "w", zipfile.ZIP_STORED) as z:
        for t in done:
            z.write(out / f"{t}.onnx", f"{t}.onnx")
            z.write(out / f"{t}.json", f"{t}.json")
    print(f"\nmodels.zip -> {out / 'models.zip'}  ({', '.join(done)})")


if __name__ == "__main__":
    main()
