#!/bin/bash
# Build the v3 training set: corpus v3 (suffixes made consistent), 5 fonts, ~660k lines.
# Run inside Ubuntu:   bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/make_dataset_v3.sh
# Resumable: finished parts are skipped when you run it again.
set -e
source ~/kraken-env/bin/activate
python -c "import uharfbuzz, fontTools" 2>/dev/null || pip install -q uharfbuzz fonttools
S=/mnt/d/RECOVERY_FERTIG/LANG/mongolian
SRC=$S/mongol_ocr
FD=$S/fonts
W=~/mongol/v3
mkdir -p $W/lines $W/logs && cd $W
cp $SRC/{gen_lines,hb_render,suffix_rules,filter_lines,build_lexicon,mn_shape,normalize_crawled}.py .
cp -r $SRC/bgtex .

# 1) corpus with consistent case suffixes (grammar rules) + matching lexicon
if [ ! -f corpus_v3_fixed.txt ]; then
python - <<'PY'
from suffix_rules import fix_suffixes
n = 0
with open('corpus_v3.txt', encoding='utf-8') as f, open('corpus_v3_fixed.txt', 'w', encoding='utf-8') as g:
    for line in f:
        line, c = fix_suffixes(line); n += c; g.write(line)
print(n, 'suffixes corrected in the corpus')
PY
python build_lexicon.py --text corpus_v3_fixed.txt --font $S/monbaiti.ttf --out lexicon.json
cp lexicon.json $SRC/lexicon.json; [ -f lexicon_context.json ] && cp lexicon_context.json $SRC/ || true
fi

# 2) render: name  count  seed  mode  orientation  font
#    Baiti goes through Chrome (vertical columns, upright digits); the Mongolfont fonts
#    through HarfBuzz (Chrome cannot shape them), orientation is ignored there.
cat > jobs.txt <<JOBS
baiti_tv1 40000 301 text --vertical $S/monbaiti.ttf
baiti_tv2 40000 302 text --vertical $S/monbaiti.ttf
baiti_tv3 40000 303 text --vertical $S/monbaiti.ttf
baiti_tv4 40000 304 text --vertical $S/monbaiti.ttf
baiti_th1 40000 305 text - $S/monbaiti.ttf
baiti_nv1 30000 306 numbers --vertical $S/monbaiti.ttf
baiti_nh1 10000 307 numbers - $S/monbaiti.ttf
baiti_lv1 30000 308 latin --vertical $S/monbaiti.ttf
baiti_lh1 10000 309 latin - $S/monbaiti.ttf
white_t1 40000 311 text - $FD/mnglwhiteaat.ttf
white_t2 40000 312 text - $FD/mnglwhiteaat.ttf
white_n1 20000 313 numbers - $FD/mnglwhiteaat.ttf
white_l1 15000 314 latin - $FD/mnglwhiteaat.ttf
art_t1 40000 321 text - $FD/mnglartaat.ttf
art_t2 40000 322 text - $FD/mnglartaat.ttf
art_n1 20000 323 numbers - $FD/mnglartaat.ttf
art_l1 15000 324 latin - $FD/mnglartaat.ttf
title_t1 30000 331 text - $FD/mngltitleaat.ttf
title_t2 30000 332 text - $FD/mngltitleaat.ttf
title_n1 15000 333 numbers - $FD/mngltitleaat.ttf
title_l1 10000 334 latin - $FD/mngltitleaat.ttf
writing_t1 25000 341 text - $FD/mnglwritingaat.ttf
writing_t2 25000 342 text - $FD/mnglwritingaat.ttf
writing_n1 10000 343 numbers - $FD/mnglwritingaat.ttf
writing_l1 5000 344 latin - $FD/mnglwritingaat.ttf
JOBS
gen() {
  [ "$5" = "-" ] && o="" || o="$5"
  if [ -f lines/$1/.done ]; then echo "skip $1 (already done)"; return; fi
  rm -rf lines/$1
  python gen_lines.py --text corpus_v3_fixed.txt --font "$6" --fallback $S/monbaiti.ttf --bg bgtex \
      --out lines/$1 --n $2 --seed $3 --mode $4 $o > logs/$1.log 2>&1 && touch lines/$1/.done
  echo "finished $1  ($(ls lines/$1 | grep -c png) lines)"
}
export -f gen; export S
xargs -P ${PARALLEL:-4} -L 1 bash -c 'gen "$@"' _ < jobs.txt

# 3) lists: 6000 validation lines (all fonts mixed), rest training; drop lines that break CTC
find $W/lines -name '*.png' | shuf --random-source=<(yes) > all.txt
head -n 6000 all.txt > val_v3.txt
tail -n +6001 all.txt > train_v3.txt
python filter_lines.py train_v3.txt val_v3.txt
wc -l train_v3_safe.txt val_v3_safe.txt
echo "DONE - next: bash $SRC/train_v3.sh"
