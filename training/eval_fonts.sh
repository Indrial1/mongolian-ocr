#!/bin/bash
# Accuracy per font of the best model (V=v4b) on the v4 validation lines. CPU, ~10 min.
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/eval_fonts.sh
set -e
source ~/kraken-env/bin/activate
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
W=~/mongol/compare; mkdir -p $W && cd $W
cp $SRC/{eval_fonts,eval_spell,eval_corrected,correct_text,mn_shape,brackets,suffix_rules,unicode_rules,apply_spelling}.py $SRC/lexicon*.json .
cp $SRC/../mongol_spelling_changes_clean.csv spelling.csv
V=${V:-v4b}
BEST=$(ls ~/mongol/$V/model_$V/checkpoint_*-0.*.ckpt | sed 's/-v1//' | sort -t- -k2 -n | tail -1)
BEST=$(ls ${BEST%.ckpt}*.ckpt | head -1)
echo "model: $BEST"
[ ${V}_best.safetensors -nt "$BEST" ] || ketos convert -o ${V}_best.safetensors "$BEST"
python eval_fonts.py --list ~/mongol/v4/val_v4_clean.txt --model ${V}_best.safetensors --spelling spelling.csv | tee eval_fonts_${V}.txt
cp eval_fonts_${V}.txt $SRC/../eval_fonts_${V}.txt
