#!/usr/bin/env bash
# End-to-end plumbing test on fake data (CPU, ~minutes). Run from the training/ folder.
set -euo pipefail
RAW=${1:-/tmp/fake_raw}
WORK=${2:-/tmp/rs_smoke}
rm -rf "$WORK"; mkdir -p "$WORK"
python tests/make_fake_datasets.py "$RAW"
P="python prepare_data.py --out $WORK/data"
$P odir --root "$RAW/odir"
$P rfmid --root "$RAW/rfmid"
$P aptos --root "$RAW/aptos"
$P ddr --root "$RAW/ddr"
$P idrid --root "$RAW/idrid"
$P refuge --images "$RAW/refuge/images" --masks "$RAW/refuge/masks"
$P kermany --root "$RAW/kermany"
$P octdl --root "$RAW/octdl"
$P duke --root "$RAW/duke"
$P octseg --images "$RAW/retouch/images" --masks "$RAW/retouch/masks" --mapping "1:irf,2:srf,3:ped" --name retouch
M="$WORK/data/manifests"
C="--out $WORK/ckpt --epochs 1 --workers 0 --no-pretrained"
python train_cls.py --task fundus_cls --manifests "$M/fundus_*.csv" --size 128 --batch 8 --epoch-samples 64 $C
python train_cls.py --task oct_cls --manifests "$M/oct_*.csv" --size 128 --batch 8 --epoch-samples 64 $C
python train_cls.py --task router --manifests "$M/*.csv" --other-dir "$RAW/other" --size 96 --batch 8 --max-per-class 40 $C
python train_seg.py --task fundus_seg --manifests "$M/fundusseg_*.csv" --size 128 --batch 4 --repeat 1 $C
python train_seg.py --task oct_seg --manifests "$M/octseg_*.csv" --size 128 --batch 4 --repeat 1 $C
python export_onnx.py --ckpt-dir "$WORK/ckpt" --out "$WORK/exported"
ls -la "$WORK/exported"
echo "SMOKE TEST PASSED"
