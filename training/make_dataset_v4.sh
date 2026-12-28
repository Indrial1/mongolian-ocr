#!/bin/bash
# v4 fine-tune data: ~250k new lines in the 26 fonts of fonts/fonts_v4.txt (weighted),
# plus 100k old v3 lines so the model does not forget. Resumable: run it again after a stop.
#   nohup bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/make_dataset_v4.sh > ~/mongol/v4/make.log 2>&1 &
# Stop everything:  pkill -f make_dataset_v4.sh; pkill -f "xargs -P"; pkill -f gen_lines.py
set -e
source ~/kraken-env/bin/activate
S=/mnt/d/RECOVERY_FERTIG/LANG/mongolian
SRC=$S/mongol_ocr
W=~/mongol/v4; V3=~/mongol/v3
mkdir -p $W/lines $W/logs && cd $W
cp $SRC/{gen_lines,hb_render,filter_lines,clean_lists,mn_shape}.py .
cp -r $SRC/bgtex .
# corpus v4 = corpus v3 (suffixes fixed) + daily Q&A corpus (te ri ge le hu & Siriguleng Wang, sciencedb 00347)
if [ ! -f corpus.txt ]; then
  cp $SRC/{build_corpus,normalize_crawled,suffix_rules,build_lexicon,apply_spelling,unicode_rules}.py .
  python build_corpus.py --font $S/monbaiti.ttf --out qa_built.txt $S/qa_clean.txt
  python - <<'PY'
import random
from suffix_rules import fix_suffixes
qa, n = [], 0
for l in open('qa_built.txt', encoding='utf-8'):
    l, c = fix_suffixes(l.rstrip('\n')); n += c
    if l: qa.append(l)
old = [l.rstrip('\n') for l in open(__import__('os').path.expanduser('~/mongol/v3/corpus_v3_fixed.txt'), encoding='utf-8')]
seen = set(old); add = [l for l in qa if l not in seen]
allc = old + add; random.Random(4).shuffle(allc)
# one standard spelling per word (cleaned list, status=apply)
from apply_spelling import Speller
sp = Speller('/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_spelling_changes_clean.csv')
allc = [sp.fix(l) for l in allc]
print(f'spelling list: {sp.changed} words standardised')
open('corpus.txt', 'w', encoding='utf-8').write('\n'.join(allc) + '\n')
print(f'Q&A: {len(add)} new lines added ({n} suffixes corrected) -> corpus.txt {len(allc)} lines')
PY
  python build_lexicon.py --text corpus.txt --font $S/monbaiti.ttf --out lexicon.json
  cp lexicon.json $SRC/lexicon.json; [ -f lexicon_context.json ] && cp lexicon_context.json $SRC/ || true
fi
TOTAL=${TOTAL:-250000}

# 1) job list from fonts_v4.txt: per font 75% text, 15% numbers, 10% latin
python - "$S" "$TOTAL" <<'PY' > jobs.txt
import sys, re
S, total = sys.argv[1], int(sys.argv[2])
fonts = []
for l in open(S + '/fonts/fonts_v4.txt', encoding='utf-8'):
    l = l.split('#')[0].rstrip()
    m = re.match(r'(.+?\.(?:ttf|otf|TTF|OTF))\s+(\d+)', l)
    if m: fonts.append((m.group(1).strip(), int(m.group(2))))
wsum = sum(w for _, w in fonts); seed = 401
for i, (f, w) in enumerate(fonts):
    n = total * w / wsum
    name = f"{i:02d}" + re.sub(r'[^A-Za-z0-9]+', '', f.split('/')[-1].rsplit('.', 1)[0])[:12]
    for mode, share in (('text', .75), ('numbers', .15), ('latin', .10)):
        k = int(n * share)
        if k >= 50:
            print(f"{name}_{mode[0]} {k} {seed} {mode} --vertical \"{S}/{f}\""); seed += 1
PY
echo "$(wc -l < jobs.txt) jobs, $(awk '{s+=$2} END {print s}' jobs.txt) lines"

gen() {
  if [ -f lines/$1/.done ]; then echo "skip $1"; return; fi
  rm -rf lines/$1
  python gen_lines.py --text corpus.txt --font "$6" --fallback $S/monbaiti.ttf --bg bgtex \
      --out lines/$1 --n $2 --seed $3 --mode $4 $5 > logs/$1.log 2>&1 && touch lines/$1/.done
  echo "finished $1  ($(ls lines/$1 | grep -c png) lines)"
}
export -f gen; export S
xargs -P ${PARALLEL:-4} -L 1 bash -c 'gen "$@"' _ < jobs.txt

# 2) lists: new lines (4000 validation) + 100k old v3 training lines
find $W/lines -name '*.png' | shuf --random-source=<(yes) > new_all.txt
head -n 4000 new_all.txt > val_v4.txt
tail -n +4001 new_all.txt > train_new.txt
shuf -n 100000 --random-source=<(yes) $V3/train_v3_clean.txt > old_v3.txt
cat train_new.txt old_v3.txt | shuf --random-source=<(yes) > train_v4.txt
python filter_lines.py train_v4.txt val_v4.txt
python clean_lists.py train_v4_safe.txt val_v4_safe.txt
wc -l train_v4_clean.txt val_v4_clean.txt
echo "DONE - next: bash $SRC/train_v4.sh --freq 0.1"
