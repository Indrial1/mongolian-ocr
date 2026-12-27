#!/bin/bash
# Best checkpoint of a model version -> ONNX for the Windows app, checked against Kraken,
# then copied into the app's models folder on the Desktop.
#   V=v4b bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/export_model.sh
set -e
source ~/kraken-env/bin/activate
V=${V:-v4b}
APP=/mnt/c/Users/Liesk/Desktop/mongolian-ocr
W=~/mongol/export; mkdir -p $W && cd $W
python -c "import onnx, onnxruntime" 2>/dev/null || pip install -q onnx onnxruntime
BEST=$(ls ~/mongol/$V/model_$V/checkpoint_*-0.*.ckpt | sed 's/-v1//' | sort -t- -k2 -n | tail -1)
BEST=$(ls ${BEST%.ckpt}*.ckpt | head -1)
echo "best checkpoint: $BEST"
ketos convert -o mongol_$V.safetensors "$BEST"
python $APP/tools/export_onnx.py mongol_$V.safetensors mongol_$V.onnx
LINES=$(ls ~/mongol/v4/lines/*_t/*.png | shuf -n 40 --random-source=<(yes))
python $APP/tools/validate_onnx.py mongol_$V.safetensors mongol_$V.onnx $LINES | tail -8
cp mongol_$V.onnx mongol_$V.codec.json $APP/models/
echo "copied to $APP/models - restart the app and pick mongol_$V.onnx"
