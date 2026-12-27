#!/bin/bash
# v4b = v4 fine-tuned with --no-reorder: Kraken's bidi reordering removed the MVS (U+180E,
# bidi class BN) from every training label, so v4 never learned it. Same data as v4.
# First run starts from the best v4 checkpoint, later runs resume from the newest v4b checkpoint. Stops after HOURS (default 11) with a checkpoint.
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/train_v4b.sh --freq 0.1
#   HOURS=13 bash .../train_v4b.sh --freq 0.1
# Status file for Claude: D:\RECOVERY_FERTIG\LANG\mongolian\train_status.txt
source ~/kraken-env/bin/activate
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
mkdir -p ~/mongol/v4b && cd ~/mongol/v4b; ln -sf ~/mongol/v4/train_v4_clean.txt ~/mongol/v4/val_v4_clean.txt .
cp $SRC/ketos_capped.py .
export FORCE_COLOR=1
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:256
LAST=$(ls -t model_v4b/*.ckpt 2>/dev/null | head -1)
if [ -n "$LAST" ]; then
  START="--resume $LAST"; echo "continuing from $LAST"
else
  BEST=$(ls ~/mongol/v4/model_v4/checkpoint_*-0.*.ckpt | sed 's/-v1//' | sort -t- -k2 -n | tail -1)
  BEST=$(ls ${BEST%.ckpt}*.ckpt | head -1)
  [ -s v4_start.safetensors ] || ketos convert -o v4_start.safetensors "$BEST" || exit 1
  START="-i v4_start.safetensors --resize union"; echo "fine-tuning from $BEST"
fi
( while sleep 600; do { date; ls -la model_v4b/ 2>/dev/null; tail -c 1500 train_v4b.log; } > $SRC/../train_status.txt 2>&1; done ) &
STATUS_PID=$!
echo "start $(date)  -  stops at $(date -d "+${HOURS:-11} hours")" | tee -a train_v4b.log
VRAM_CAP=0.6 timeout -s INT -k 15m ${HOURS:-11}h python ketos_capped.py -d cuda:0 --workers 12 train -f path \
  -t train_v4_clean.txt -e val_v4_clean.txt --normalization NFC --no-normalize-whitespace --no-reorder --no-augment \
  -B 2 --lag 5 -N 10 -r 0.0001 --warmup 500 \
  -o model_v4b $START "$@" 2>&1 | tee -a train_v4b.log
echo "stopped $(date)" | tee -a train_v4b.log
kill $STATUS_PID 2>/dev/null; { date; echo STOPPED; ls -la model_v4b/; tail -c 1500 train_v4b.log; } > $SRC/../train_status.txt
