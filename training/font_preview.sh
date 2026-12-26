#!/bin/bash
# Render 4 test lines per font with the real line generator (Chrome) and put them
# on one sheet: D:\RECOVERY_FERTIG\LANG\mongolian\fonts\preview.png
source ~/kraken-env/bin/activate
S=/mnt/d/RECOVERY_FERTIG/LANG/mongolian
W=~/mongol/fonttest; rm -rf $W; mkdir -p $W && cd $W
cp $S/mongol_ocr/{gen_lines,mn_shape}.py .
head -2000 $S/Mongolian_SentenceDatabase.txt > sample.txt
for f in $S/monbaiti.ttf $S/fonts/mngl*.ttf; do
  n=$(basename $f .ttf)
  python gen_lines.py --text sample.txt --font $f --out out/$n --n 4 --batch 4 --seed 7 --vertical > /dev/null 2>&1 \
    && echo "ok   $n" || echo "FAIL $n"
done
python - <<'PY'
from PIL import Image, ImageDraw
from pathlib import Path
rows=[]
for d in sorted(Path('out').iterdir()):
    for p in sorted(d.glob('*.png'))[:4]:
        im=Image.open(p).convert('L'); im=im.resize((int(im.width*60/im.height),60))
        lab=Image.new('L',(im.width+240,64),255); lab.paste(im,(240,2))
        ImageDraw.Draw(lab).text((5,25),d.name,fill=0); rows.append(lab)
W=min(2400,max(r.width for r in rows)); sheet=Image.new('L',(W,64*len(rows)),255)
for i,r in enumerate(rows): sheet.paste(r,(0,64*i))
sheet.save('/mnt/d/RECOVERY_FERTIG/LANG/mongolian/fonts/preview.png'); print('sheet saved')
PY
