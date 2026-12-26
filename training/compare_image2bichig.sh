#!/bin/bash
# Head-to-head: our v3 model vs tugstugi/image2bichig on the same 500 test lines (CPU only,
# so it can run while the training uses the GPU).
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/compare_image2bichig.sh
set -e
source ~/kraken-env/bin/activate
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
W=~/mongol/compare; mkdir -p $W && cd $W
cp $SRC/{compare_image2bichig,eval_corrected,correct_text,mn_shape,brackets}.py . 2>/dev/null || true
[ -d mongolian-nlp ] || git clone -q --depth 1 https://github.com/tugstugi/mongolian-nlp.git
if [ ! -s image2bichig.pth ]; then
  python -c "import gdown" 2>/dev/null || pip install -q gdown
  gdown -q 1FBnyrgBLVAxWXgmPGvRFMQX__nk32iND -O image2bichig.pth
fi
# our best checkpoint so far (highest accuracy in the file name) -> model file
BEST=$(ls ~/mongol/v3/model_v3/checkpoint_*-0.*.ckpt | sort -t- -k2 -n | tail -1)
echo "our model: $BEST"
if [ ! -s v3_best.safetensors ] || [ "$BEST" -nt v3_best.safetensors ]; then
  ketos convert -o v3_best.safetensors "$BEST" || { echo; echo "CONVERT FAILED - send Claude this:"; ketos convert --help; exit 1; }
fi
python compare_image2bichig.py --list ~/mongol/v3/val_v3_clean.txt --ours v3_best.safetensors \
  --theirs image2bichig.pth --repo mongolian-nlp/image2bichig --n 500 | tee result.txt
cp result.txt $SRC/../compare_result.txt
