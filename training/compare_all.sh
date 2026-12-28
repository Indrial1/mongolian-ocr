#!/bin/bash
# Newest model (V=v4b) vs image2bichig vs PaddleOCR-VL-1.8 on the same 200 lines. CPU, ~5 min.
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/compare_all.sh
set -e
source ~/kraken-env/bin/activate
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
W=~/mongol/compare; cd $W
[ -s paddlevl_out.json ] || { echo "paddlevl_out.json missing - run compare_paddlevl.sh first"; exit 1; }
cp $SRC/{compare_all,compare_image2bichig,eval_spell,eval_corrected,correct_text,mn_shape,brackets,suffix_rules,unicode_rules}.py $SRC/lexicon*.json .
V=${V:-v4b}
BEST=$(ls ~/mongol/$V/model_$V/checkpoint_*-0.*.ckpt | sed 's/-v1//' | sort -t- -k2 -n | tail -1)
BEST=$(ls ${BEST%.ckpt}*.ckpt | head -1)
echo "our model: $BEST"
[ ${V}_best.safetensors -nt "$BEST" ] || ketos convert -o ${V}_best.safetensors "$BEST"
python compare_all.py --paddle paddlevl_out.json --ours ${V}_best.safetensors --theirs image2bichig.pth \
  --repo mongolian-nlp/image2bichig --lexicon lexicon.json --font /mnt/c/Windows/Fonts/monbaiti.ttf | tee compare_all.txt
cp compare_all.txt $SRC/../compare_all.txt; cp compare_all_out.json $SRC/../compare_all_out.json
