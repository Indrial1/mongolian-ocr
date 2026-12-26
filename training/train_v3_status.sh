#!/bin/bash
# Train v3 from scratch, one night at a time. Every run stops by itself after HOURS
# (default 11, max sensible 14) and saves a checkpoint; the next run continues from it.
#   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/train_v3_status.sh  (same as train_v3.sh + status file D:\RECOVERY_FERTIG\LANG\mongolian\train_status.txt)
#   HOURS=13 bash .../train_v3.sh        (longer night)
source ~/kraken-env/bin/activate
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
cd ~/mongol/v3
cp $SRC/ketos_capped.py $SRC/clean_lists.py .
[ -f train_v3_clean.txt ] || python clean_lists.py train_v3_safe.txt val_v3_safe.txt
export FORCE_COLOR=1
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:256
LAST=$(ls -t model_v3/*.ckpt 2>/dev/null | head -1)
RES=""; [ -n "$LAST" ] && RES="--resume $LAST" && echo "continuing from $LAST"
# status file on D: (readable from Windows / by Claude): checkpoints + last log lines, every 10 min
( while sleep 600; do { date; ls -la model_v3/ 2>/dev/null; tail -c 1500 train_v3.log; } > $SRC/../train_status.txt 2>&1; done ) &
STATUS_PID=$!
echo "start $(date)  -  stops at $(date -d "+${HOURS:-11} hours")" | tee -a train_v3.log
VRAM_CAP=0.6 timeout -s INT -k 15m ${HOURS:-11}h python ketos_capped.py -d cuda:0 --workers 12 train -f path \
  -t train_v3_clean.txt -e val_v3_clean.txt --normalization NFC --no-augment \
  -B 2 --lag 5 -N 30 -r 0.0003 --warmup 2000 \
  -s '[1,120,0,1 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 Mp2,1 Cr3,9,64 Do0.1,2 S1(1x0)1,3 Lbx256 Do0.1,2 Lbx256 Do0.1,2 Lbx256 Do]' \
  -o model_v3 $RES "$@" 2>&1 | tee -a train_v3.log
echo "stopped $(date)" | tee -a train_v3.log
kill $STATUS_PID 2>/dev/null; { date; echo STOPPED; ls -la model_v3/; tail -c 1500 train_v3.log; } > $SRC/../train_status.txt
ls -t model_v3/*.ckpt | head -3
