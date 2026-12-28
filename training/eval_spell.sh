#!/bin/bash
# Raw vs spellchecked accuracy of the best checkpoint (V=v4 default, V=v3 for the old model) (CPU, ~5 min).
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/eval_spell.sh
set -e
source ~/kraken-env/bin/activate
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
W=~/mongol/compare; mkdir -p $W && cd $W
cp $SRC/{eval_spell,eval_corrected,correct_text,mn_shape,brackets,suffix_rules,unicode_rules}.py $SRC/lexicon*.json .
V=${V:-v4}; LIST=${LIST:-$HOME/mongol/v4/val_v4_clean.txt}
BEST=$(ls ~/mongol/$V/model_$V/checkpoint_*-0.*.ckpt | sed 's/-v1//' | sort -t- -k2 -n | tail -1)
BEST=$(ls ${BEST%.ckpt}*.ckpt | head -1)
echo "best checkpoint: $BEST"
[ ${V}_best.safetensors -nt "$BEST" ] || ketos convert -o ${V}_best.safetensors "$BEST"
python eval_spell.py --list $LIST --model ${V}_best.safetensors \
  --lexicon lexicon.json --font /mnt/c/Windows/Fonts/monbaiti.ttf --n 500 $([ "$V" = v3 ] || echo --no-join) | tee eval_spell_${V}.txt
cp eval_spell_${V}.txt $SRC/../eval_spell_${V}.txt
