#!/bin/bash
# Live view:  watch -n 30 bash /mnt/d/RECOVERY_FERTIG/LANG/mongolian/mongol_ocr/dataset_status.sh v4
cd ~/mongol/${1:-v3} 2>/dev/null || exit
tot=0; want=0
while read name n rest; do
  have=$(ls lines/$name 2>/dev/null | grep -c '\.png$'); tot=$((tot+have)); want=$((want+n))
  st=$([ -f lines/$name/.done ] && echo done || ([ $have -gt 0 ] && echo running || echo waiting))
  printf "%-12s %-8s %7d / %d\n" $name $st $have $n
done < jobs.txt
echo; echo "total $tot / $want lines ($((100*tot/want))%)"
