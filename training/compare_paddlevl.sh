#!/bin/bash
# PaddleOCR-VL-1.8 vs our model on the same 200 test lines. Uses the GPU next to the training
# (~3 GB), so the training gets a bit slower while it runs.
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/compare_paddlevl.sh
set -e
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
W=~/mongol/compare; mkdir -p $W && cd $W
cp $SRC/{paddlevl_ocr,compare_paddlevl,eval_spell,eval_corrected,correct_text,mn_shape,brackets,suffix_rules}.py $SRC/lexicon*.json .
if [ ! -d ~/paddlevl-env ]; then
  python3 -m venv ~/paddlevl-env
  ~/paddlevl-env/bin/pip install -q "transformers[torch,vision]==5.25.0" accelerate einops
fi
~/paddlevl-env/bin/python -c "import einops" 2>/dev/null || ~/paddlevl-env/bin/pip install -q einops
[ -s paddlevl_out.json ] || ~/paddlevl-env/bin/python paddlevl_ocr.py --list ~/mongol/v3/val_v3_clean.txt --n ${N:-200} --out paddlevl_out.json
source ~/kraken-env/bin/activate
[ -s v3_best.safetensors ] || { echo "run eval_spell.sh first"; exit 1; }
python compare_paddlevl.py --json paddlevl_out.json --model v3_best.safetensors \
  --lexicon lexicon.json --font /mnt/c/Windows/Fonts/monbaiti.ttf | tee paddlevl_result.txt
cp paddlevl_result.txt $SRC/../paddlevl_result.txt
