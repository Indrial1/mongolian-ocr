#!/bin/bash
# Raw vs spellchecked accuracy of the best v3 checkpoint (CPU, ~5 min).
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/eval_spell.sh
set -e
source ~/kraken-env/bin/activate
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
W=~/mongol/compare; mkdir -p $W && cd $W
cp $SRC/{eval_spell,eval_corrected,correct_text,mn_shape,brackets,suffix_rules}.py $SRC/lexicon*.json .
BEST=$(ls ~/mongol/v3/model_v3/checkpoint_*-0.*.ckpt | sed 's/-v1//' | sort -t- -k2 -n | tail -1)
BEST=$(ls ${BEST%.ckpt}*.ckpt | head -1)
echo "best checkpoint: $BEST"
[ v3_best.safetensors -nt "$BEST" ] || ketos convert -o v3_best.safetensors "$BEST"
python eval_spell.py --list ~/mongol/v3/val_v3_clean.txt --model v3_best.safetensors \
  --lexicon lexicon.json --font /mnt/c/Windows/Fonts/monbaiti.ttf --n 500 | tee eval_spell_result.txt
cp eval_spell_result.txt $SRC/../eval_spell_result.txt
