#!/bin/bash
# Crawl every [todo] site in websites.txt, 3 sites at a time (each site still
# gets only one polite request every 1.5 s). Resumable: just run it again.
# Output: ~/mongol/test/sites/<host>.txt (+ _menksoft.txt, converted to _unicode.txt)
# Live view in a second window:  watch -n 10 python3 ~/mongol/test/crawl_status.py
SRC=/mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr
W=~/mongol/test
PAGES=${PAGES:-2000}
PARALLEL=${PARALLEL:-3}
mkdir -p $W/sites
cp $SRC/crawl_mongol_text.py $SRC/menksoft2unicode.py $SRC/crawl_status.py $SRC/websites.txt $W/
cd $W

crawl_one() {   # $1 = all start URLs of one site, space-separated
  local first=${1%% *}
  local host=$(echo "$first" | cut -d/ -f3)
  local root=$(echo "$first" | cut -d/ -f1-3)/
  local out=sites/$host
  [ -f $out.done ] && { echo "already done: $host"; return; }
  if [[ "$first" == *"/cmpn/"* ]]; then
    python3 crawl_mongol_text.py --template "$root""en/cmpn/issue/{}/" --range 1 2000 \
      --include "/cmpn/" --insecure --max-pages $PAGES --out $out > $out.log 2>&1
  else
    python3 crawl_mongol_text.py $1 $root --insecure --max-pages $PAGES --out $out > $out.log 2>&1
  fi
  if [ -s ${out}_menksoft.txt ]; then
    python3 menksoft2unicode.py ${out}_menksoft.txt ${out}_unicode.txt >> $out.log 2>&1
  fi
  touch $out.done
}
export -f crawl_one; export PAGES

# one line per site: the link plus any "+N more start pages" links
grep '\[todo\]' websites.txt | grep -oE 'https?://[^ ]+' | python3 -c '
import sys
from urllib.parse import urlparse
sites = {}
for u in sys.stdin.read().split():
    h = urlparse(u).netloc.lower() + ("/cmpn" if "/cmpn/" in u else "")
    sites.setdefault(h, []).append(u)
for us in sites.values(): print(" ".join(us))
' | xargs -P $PARALLEL -I{} bash -c 'crawl_one "{}"'
echo; echo "ALL SITES FINISHED"; python3 crawl_status.py
